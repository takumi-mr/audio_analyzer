from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from functools import partial
from typing import Any

import librosa
import numpy as np
import torch
from scipy.signal import savgol_filter

from analyzer.parallel import run_parallel
from effect.dsp import (
    FxContext,
    db,
    fill_blocks,
    limiter_gain,
    modulated_delay,
    rms,
    time_stretch,
    vinyl_noise,
)
from effect.presets import PRESETS, DrumPart, GenrePreset, NotePart
from effect.synth import drum_sample, parse_chord, tone

# 伴奏のステム。guitar と piano は6ステムの分離にだけあり、other と同じ加工をかける
ACCOMPANIMENT_STEMS = ("guitar", "piano", "other")

# transform の on_progress に渡す工程の名前 (実行順)
STAGES = ("stretch", "effects", "generate", "master")

VELOCITY = {"X": 1.0, "x": 0.7, "o": 0.38}


@dataclass
class TransformResult:
    stems: dict[str, np.ndarray]  # 各 (2, samples)
    sample_rate: int
    tempo_bpm: float
    time_ratio: float  # 変換後の長さ / 原曲の長さ


@dataclass
class _Score:
    """生成パートを配置するための、変換後の時間軸上の楽曲情報"""

    sr: int
    n: int
    beats: np.ndarray  # 拍の時刻 (秒)。必ず小節頭から始まる
    chords: list[tuple[float, float, tuple[int, int, tuple[int, ...]]]]
    chorus_starts: list[float]
    tuning: float  # 440Hz基準からのずれ (半音)
    preset: GenrePreset
    rng: np.random.Generator = field(default_factory=lambda: np.random.default_rng(11))

    @property
    def bars(self) -> int:
        return (len(self.beats) + 3) // 4

    def step_time(self, bar: int, step: int, humanize: bool = True) -> float:
        """小節内の16分ステップをスウィング・揺らぎ込みの時刻に変換する"""
        pos = bar * 4 + step / 4
        p = self.preset
        if p.swing_unit == 16 and step % 2 == 1:
            pos += p.swing * 0.25
        elif p.swing_unit == 8 and step % 4 == 2:
            pos += p.swing * 0.5
        last = len(self.beats) - 1
        if pos > last:
            tail = self.beats[-1] - self.beats[-2]
            at = self.beats[-1] + (pos - last) * tail
        else:
            at = float(np.interp(pos, np.arange(last + 1), self.beats))
        if humanize and p.humanize_ms:
            at += self.rng.normal(0, p.humanize_ms / 1000)
        return at

    def chord_at(self, time: float) -> tuple[int, int, tuple[int, ...]] | None:
        for start, end, chord in self.chords:
            if start - 0.05 <= time < end - 0.05:
                return chord
        return None


class GenreTransformer:
    """
    分離済みステムを別ジャンル風にリミックスする。

    1. 原曲の拍を検出し、目標テンポへタイムストレッチ
    2. ステムごとにジャンル別エフェクトを適用
    3. 拍とコード進行に沿ったドラム・ベース・和音を生成して重ねる
    4. 音量を原曲に揃え、全ステム共通のリミッターを掛ける
    """

    def transform(
        self,
        stems: dict[str, np.ndarray],
        sample_rate: int,
        genre: str,
        chords: list[dict[str, Any]] | None = None,
        chorus_sections: list[dict[str, float]] | None = None,
        tempo_bpm: float | None = None,
        intensity: float = 1.0,
        beat_times: list[float] | None = None,
        downbeat_times: list[float] | None = None,
        on_progress: Callable[[str, float], None] | None = None,
    ) -> TransformResult:
        """on_progress には、STAGES の工程名と、その工程の進み具合 (0〜1) を渡す"""
        report = on_progress or (lambda stage, done: None)
        preset = PRESETS.get(genre)
        if preset is None:
            raise ValueError(f"Unknown genre preset: {genre}")
        if not stems:
            raise ValueError("変換するステムがありません。")
        if not 0.0 <= intensity <= 1.0:
            raise ValueError("intensity は 0.0〜1.0 で指定してください。")

        length = max(s.shape[1] for s in stems.values())
        stems = {
            k: np.pad(s, ((0, 0), (0, length - s.shape[1]))).astype(np.float32)
            for k, s in stems.items()
        }
        source_rms = rms(sum(stems.values()))  # type: ignore[arg-type]
        chords = chords or []

        # 1. 拍の検出とテンポ変更
        beats = self._track_beats(stems, sample_rate, tempo_bpm, beat_times)
        beats = self._align_to_bar(beats, stems, sample_rate, chords, downbeat_times)
        beats, rate = self._plan_tempo(beats, preset, intensity)
        if abs(rate - 1.0) > 0.005:
            print(f"[Effect: Genre] テンポを {rate:.3f} 倍に変更中...")
            stems = self._stretch(stems, rate, partial(report, "stretch"))
        else:
            rate = 1.0
        beats = beats / rate
        n = next(iter(stems.values())).shape[1]
        beat_sec = float(np.median(np.diff(beats)))
        ctx = FxContext(sample_rate, beat_sec)
        level = self._section_level(sum(stems.values()), sample_rate, beat_sec)  # type: ignore[arg-type]

        # 2. 原曲ステムへのエフェクト
        report("effects", 0.0)
        print(f"[Effect: Genre] '{preset.label}' のエフェクトを適用中...")
        processed = run_parallel(
            partial(self._process_stem, k, s, preset, ctx, intensity, "vocals" in stems)
            for k, s in stems.items()
        )
        out = dict(zip(stems, processed, strict=True))

        # 3. 生成パート
        report("generate", 0.0)
        score = _Score(
            sr=sample_rate,
            n=n,
            beats=beats,
            chords=[
                (c["start_sec"] / rate, c["end_sec"] / rate, parsed)
                for c in chords
                if (parsed := parse_chord(c["chord"]))
            ],
            chorus_starts=[s["start_sec"] / rate for s in chorus_sections or []],
            tuning=self._tuning(stems, sample_rate),
            preset=preset,
        )
        self._add_generated(out, score, ctx, level, source_rms, intensity)

        # 4. 全体処理
        report("master", 0.0)
        if preset.wow_ms and intensity:
            depth = preset.wow_ms * intensity
            out = {
                k: modulated_delay(s, sample_rate, depth, depth, 0.55, 0.0)
                for k, s in out.items()
            }
        mix = sum(out.values())
        gain = source_rms / max(rms(mix), 1e-9)  # type: ignore[arg-type]
        envelope = gain * limiter_gain(mix * gain, sample_rate)  # type: ignore[operator]
        scaled = run_parallel(
            partial(lambda s: (s * envelope).astype(np.float32), s)
            for s in out.values()
        )
        return TransformResult(
            stems=dict(zip(out, scaled, strict=True)),
            sample_rate=sample_rate,
            tempo_bpm=round(60.0 / beat_sec, 1),
            time_ratio=1.0 / rate,
        )

    # ------------------------------------------------------------ 拍とテンポ

    @staticmethod
    def _track_beats(
        stems: dict[str, np.ndarray],
        sr: int,
        tempo_bpm: float | None,
        beat_times: list[float] | None = None,
    ) -> np.ndarray:
        """拍の時刻列を曲全体に渡って返す。検出できない場合は等間隔の拍を仮定する"""
        rhythm = [stems[k] for k in ("drums", "bass") if k in stems]
        source = sum(rhythm) if rhythm else sum(stems.values())
        mono = np.mean(source, axis=0)  # type: ignore[arg-type]
        duration = len(mono) / sr
        guess = tempo_bpm if tempo_bpm and 30 < tempo_bpm < 300 else 110.0

        if beat_times and len(beat_times) >= 8:
            beats = np.asarray(beat_times, dtype=float)
        else:
            onset = librosa.onset.onset_strength(y=mono, sr=sr)
            _, beats = librosa.beat.beat_track(
                onset_envelope=onset, sr=sr, start_bpm=guess, units="time"
            )
            beats = np.asarray(beats, dtype=float)
        if len(beats) < 8:
            return np.arange(0, max(duration, 4 * 60 / guess), 60 / guess)

        # フレーム量子化による揺れを均し、生成パートが機械的にヨレるのを防ぐ
        window = min(17, len(beats) - (len(beats) + 1) % 2)
        beats = np.asarray(savgol_filter(beats, window, 1), dtype=np.float64)
        # 曲頭・曲尾まで外挿
        head = float(np.median(np.diff(beats[:9])))
        tail = float(np.median(np.diff(beats[-9:])))
        before = np.arange(beats[0] - head, -head * 0.25, -head)[::-1]
        after = np.arange(beats[-1] + tail, duration, tail)
        return np.concatenate([before, beats, after])

    @staticmethod
    def _align_to_bar(
        beats: np.ndarray,
        stems: dict[str, np.ndarray],
        sr: int,
        chords: list[dict[str, Any]],
        downbeat_times: list[float] | None = None,
    ) -> np.ndarray:
        """
        小節頭から始まる拍列にする。小節頭が検出済みならその多数決で、
        なければコードチェンジと低域の強さから位相を推定する
        """
        detected = downbeat_times is not None and len(downbeat_times) >= 2
        marks = downbeat_times if detected else [c["start_sec"] for c in chords]
        scores = np.zeros(4)
        for t in marks or []:
            nearest = int(np.argmin(np.abs(beats - t)))
            scores[nearest % 4] += 1.0
        scores /= max(scores.sum(), 1.0)

        low_parts = (
            [] if detected else [stems[k] for k in ("drums", "bass") if k in stems]
        )
        if low_parts:
            low = np.mean(sum(low_parts), axis=0)  # type: ignore[arg-type]
            hop = 512
            spec = np.abs(librosa.stft(low, n_fft=2048, hop_length=hop))
            bins = librosa.fft_frequencies(sr=sr, n_fft=2048) < 120
            energy = spec[bins].sum(axis=0)
            frames = np.clip((beats * sr / hop).astype(int), 0, len(energy) - 1)
            kick = np.array([energy[frames[i::4]].mean() for i in range(4)])
            scores += 0.5 * kick / max(kick.sum(), 1e-9)

        phase = int(np.argmax(scores))
        if phase == 0:
            return beats
        # 曲頭の半端な拍も1小節として埋めるため、前方に拍を足す
        interval = beats[1] - beats[0]
        pickup = beats[0] - interval * np.arange(4 - phase, 0, -1)
        return np.concatenate([pickup, beats])

    @staticmethod
    def _plan_tempo(
        beats: np.ndarray, preset: GenrePreset, intensity: float
    ) -> tuple[np.ndarray, float]:
        """倍・半テンの取り方も含めて、最小のストレッチで目標テンポに近づける"""
        bpm = 60.0 / float(np.median(np.diff(beats)))
        feel = min(
            (0.5, 1.0, 2.0), key=lambda f: abs(np.log(preset.target_bpm / (bpm * f)))
        )
        if feel == 2.0:
            positions = np.arange(0, len(beats) - 0.5, 0.5)
            beats = np.interp(positions, np.arange(len(beats)), beats)
        elif feel == 0.5:
            beats = beats[::2]
        limit = preset.max_stretch
        rate = np.clip(preset.target_bpm / (bpm * feel), 1 - limit, 1 + limit)
        return beats, float(rate**intensity)

    @staticmethod
    def _stretch(
        stems: dict[str, np.ndarray], rate: float, report: Callable[[float], None]
    ) -> dict[str, np.ndarray]:
        report(0.0)
        device = "cuda" if torch.cuda.is_available() else "cpu"

        def run(name: str) -> np.ndarray:
            x = stems[name]
            # M/Sで伸縮してセンター定位を保つ。打楽器は短い窓でアタックの滲みを抑える
            n_fft = 1024 if name == "drums" else 4096
            ms = np.stack([(x[0] + x[1]) / 2, (x[0] - x[1]) / 2])
            m, s = time_stretch(ms, rate, n_fft, device)
            return np.stack([m + s, m - s])

        # GPU のメモリを使いすぎないよう、同時に動かすのは2本までにする
        with ThreadPoolExecutor(max_workers=2) as pool:
            out = {}
            for name, stretched in zip(stems, pool.map(run, stems), strict=True):
                out[name] = stretched
                report(len(out) / len(stems))
            return out

    # ------------------------------------------------------------ ステム処理

    @staticmethod
    def _process_stem(
        name: str,
        x: np.ndarray,
        preset: GenrePreset,
        ctx: FxContext,
        intensity: float,
        has_vocals: bool,
    ) -> np.ndarray:
        fx = preset.stems.get("other" if name in ACCOMPANIMENT_STEMS else name)
        if fx is None:
            return x
        wet = x
        for effect in fx.chain:
            wet = effect(wet, ctx)
        gain_db = fx.gain_db
        if name == "other" and not has_vocals:
            # 簡易分割では歌が other に残っているため、下げすぎない
            gain_db = max(gain_db, -2.0)
        return ((1 - intensity) * x + intensity * wet) * db(gain_db * intensity)

    @staticmethod
    def _section_level(mix: np.ndarray, sr: int, beat_sec: float) -> np.ndarray:
        """原曲の盛り上がりに追従する0〜1の音量カーブ。静かなイントロで生成音が浮くのを防ぐ"""
        hop = max(1, int(beat_sec * sr))
        power = np.mean(np.square(mix), axis=0)
        blocks = np.add.reduceat(power, np.arange(0, len(power), hop)) / hop
        kernel = np.ones(5) / 5
        padded = np.pad(blocks, 2, mode="edge")
        smooth = np.sqrt(np.convolve(padded, kernel, mode="valid"))
        level = smooth / max(float(np.percentile(smooth, 90)), 1e-9)
        curve = np.clip((level - 0.08) / 0.5, 0, 1)
        centers = (np.arange(len(blocks)) + 0.5) * hop
        return fill_blocks(
            (mix.shape[1],), lambda a, b: np.interp(np.arange(a, b), centers, curve)
        )

    @staticmethod
    def _tuning(stems: dict[str, np.ndarray], sr: int) -> float:
        """原曲のチューニングのずれを測り、生成音のピッチを合わせる"""
        parts = [stems[k] for k in ACCOMPANIMENT_STEMS if k in stems]
        source = np.sum(parts, axis=0) if parts else next(iter(stems.values()))
        mono = source.mean(axis=0)
        middle = len(mono) // 2
        excerpt = mono[max(0, middle - sr * 15) : middle + sr * 15]
        if rms(excerpt) < 1e-5:
            return 0.0
        return float(librosa.estimate_tuning(y=excerpt, sr=sr))

    # ------------------------------------------------------------ 生成パート

    def _add_generated(
        self,
        out: dict[str, np.ndarray],
        score: _Score,
        ctx: FxContext,
        level: np.ndarray,
        source_rms: float,
        intensity: float,
    ) -> None:
        preset = score.preset

        def add(stem: str, layer: np.ndarray, amount: float, chain: tuple = ()) -> None:
            for effect in chain:
                layer = effect(layer, ctx)
            layer = layer * level
            loudness = rms(layer)
            if loudness < 1e-7:
                return
            layer = layer * (amount * source_rms * intensity / loudness)
            out[stem] = out[stem] + layer if stem in out else layer

        jobs: list[tuple[str, Callable, Any]] = [
            ("synth", self._render_chords, preset.chords),
            ("bass", self._render_bass, preset.bass),
        ]
        for stem, render, part in jobs:
            if part and score.chords:
                add(stem, render(part, score), part.level, part.chain)

        if preset.sidechain and intensity:
            pump = self._pump(score, preset.sidechain * intensity)
            for name in ("bass", *ACCOMPANIMENT_STEMS, "synth"):
                if name in out:
                    out[name] = out[name] * pump

        if preset.drums:
            drums = preset.drums
            add("drums", self._render_drums(drums, score), drums.level, drums.chain)
        if preset.vinyl:
            noise = vinyl_noise(score.n, score.sr)
            out["other"] = out.get("other", 0) + noise * (
                preset.vinyl * source_rms * intensity
            )

    @staticmethod
    def _place(buffer: np.ndarray, sound: np.ndarray, at: int, gain: float) -> None:
        start, end = max(at, 0), min(at + sound.shape[1], buffer.shape[1])
        if end > start:
            buffer[:, start:end] += sound[:, start - at : end - at] * gain

    def _render_drums(self, part: DrumPart, score: _Score) -> np.ndarray:
        buffer = np.zeros((2, score.n), dtype=np.float32)
        for piece, pattern in part.pattern.items():
            sample = drum_sample(part.kit, piece, score.sr)
            weight = {"kick": 1.0, "snare": 0.8}.get(piece, 0.35)
            for bar in range(score.bars):
                offset = bar * 16 % len(pattern)
                for step in range(16):
                    velocity = VELOCITY.get(pattern[offset + step], 0)
                    if velocity:
                        at = int(score.step_time(bar, step) * score.sr)
                        self._place(buffer, sample, at, velocity * weight)
        crash = drum_sample(part.kit, "crash", score.sr)
        for start in score.chorus_starts:
            downbeat = score.beats[::4][np.argmin(np.abs(score.beats[::4] - start))]
            self._place(buffer, crash, int(downbeat * score.sr), 0.5)
        return buffer

    def _render_bass(self, part: NotePart, score: _Score) -> np.ndarray:
        buffer = np.zeros((2, score.n), dtype=np.float32)
        beat = float(np.median(np.diff(score.beats)))
        length = int(part.gate * beat * score.sr)
        for bar in range(score.bars):
            offset = bar * 16 % len(part.pattern)
            for step in range(16):
                mark = part.pattern[offset + step]
                if mark == ".":
                    continue
                grid = score.step_time(bar, step, humanize=False)
                chord = score.chord_at(grid)
                if chord is None:
                    continue
                root, bass, intervals = chord
                low = 28 + (bass - 28) % 12  # E1〜D#2
                note = low + {"5": 7, "8": 12}.get(mark, 0)
                if mark == "w" and step:
                    note = self._walk(
                        score, grid, beat, step // 4, low, root, intervals
                    )
                sound = tone(part.tone, note + score.tuning, length, score.sr)
                at = int(score.step_time(bar, step) * score.sr)
                self._place(buffer, sound, at, 1.0)
        return buffer

    @staticmethod
    def _walk(
        score: _Score,
        time: float,
        beat: float,
        index: int,
        low: int,
        root: int,
        intervals: tuple[int, ...],
    ) -> int:
        """2・3拍目はコードトーン、次でコードが変わる拍は半音下からのアプローチノート"""
        current, following = score.chord_at(time), score.chord_at(time + beat)
        if following and following != current:
            return 28 + (following[1] - 28) % 12 - 1
        pitch_class = root + intervals[index % len(intervals)]
        return low + (pitch_class - low) % 12

    def _render_chords(self, part: NotePart, score: _Score) -> np.ndarray:
        buffer = np.zeros((2, score.n), dtype=np.float32)
        beat = float(np.median(np.diff(score.beats)))

        def play(chord, at: float, seconds: float, velocity: float) -> None:
            length = int(seconds * score.sr)
            if length < 64:
                return
            root, _, intervals = chord
            if part.power_chord:
                base = 40 + (root - 40) % 12  # ギターの最低弦 E2 から
                notes = [base, base + 7, base + 12]
            else:
                # F#3〜F4 に密集させると転回形が自動的に決まり、声部の動きも滑らかになる
                notes = [54 + (root + i - 54) % 12 for i in intervals]
            for note in notes:
                sound = tone(part.tone, note + score.tuning, length, score.sr)
                self._place(buffer, sound, int(at * score.sr), velocity / len(notes))

        if not part.pattern:
            for start, end, chord in score.chords:
                # 余韻を次のコードに少し重ねる。長さは0.1秒単位に丸めてキャッシュを効かせる
                play(chord, start, round(end - start + 0.4, 1), 1.0)
            return buffer

        for bar in range(score.bars):
            offset = bar * 16 % len(part.pattern)
            for step in range(16):
                velocity = VELOCITY.get(part.pattern[offset + step], 0)
                if not velocity:
                    continue
                chord = score.chord_at(score.step_time(bar, step, humanize=False))
                if chord:
                    at = score.step_time(bar, step)
                    play(chord, at, part.gate * beat, velocity)
        return buffer

    @staticmethod
    def _pump(score: _Score, depth: float) -> np.ndarray:
        """拍頭で沈み、拍の後半で戻るサイドチェイン風ゲイン"""
        counts = np.arange(len(score.beats))

        def gain(a: int, b: int) -> np.ndarray:
            phase = np.interp(np.arange(a, b) / score.sr, score.beats, counts) % 1.0
            recover = np.clip(phase / 0.6, 0, 1)
            dip = 1 - depth * (0.5 + 0.5 * np.cos(np.pi * recover))
            # 拍頭直前で急に沈むとクリックになるため、最後の3%で滑らかに落とす
            fall = np.clip((phase - 0.97) / 0.03, 0, 1)
            return dip - fall * depth

        return fill_blocks((score.n,), gain)

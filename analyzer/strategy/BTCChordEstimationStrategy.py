from typing import Any

import librosa
import numpy as np
import torch

from analyzer.bass_notes import beat_bass_notes
from analyzer.beat_grid import shared_beats, tempo_from_beats
from analyzer.btc_ensemble import (
    chord_probabilities,
    ensemble_inputs,
    pool_by_beat,
)
from analyzer.IAnalysisStrategy import IAnalysisStrategy
from model.AudioSignal import AudioSignal
from model.btc.btc_loader import load_btc_model


class BTCChordEstimationStrategy(IAnalysisStrategy):
    """
    SOTA Bi-directional Transformer (BTC) と音響物理 YIN ベース追跡による
    ハイブリッド深層学習コード進行推定エンジン。

    特徴:
    1. 【BTC Bi-directional Transformer (ISMIR 2019)】:
       前後文脈のアテンションにより 170 クラス（Major, Minor, 7, maj7, min7, dim, aug, sus4, sus2, 6, mM7, m7b5 等）
       のテンション・セブンスコードを高精度に識別。
    2. 【ビート同期プーリング (Beat-synchronous Pooling)】:
       フレーム単位（約0.093s）の事後確率分布を楽曲のビート単位に統合し、微小振動・チャタリングを完全解消。
    3. 【超高速 YIN 最低音F0追跡 & オンコード合成】:
       ベース音源から 4kHz 超高速 YIN により拍ごとの最低音ピッチを抽出し、
       BTC の和音トライアドと統合してオンコード（分数コード `C/E`, `G/B` 等）を自動合成。
    4. 【堅牢なフォールバック設計】:
       モデルロードや推論に万一問題が生じた場合は、自動で高精度物理モデル（ChordEstimationStrategy）へフォールバック。
    """

    def __init__(
        self, device: torch.device | None = None, use_gpu: bool = True
    ) -> None:
        self.device = device or torch.device(
            "cuda" if use_gpu and torch.cuda.is_available() else "cpu"
        )
        self.model = None
        self.mean = 0.0
        self.std = 1.0
        self.vocab = {}
        self.is_ready = False
        self.pitch_classes = [
            "C",
            "C#",
            "D",
            "D#",
            "E",
            "F",
            "F#",
            "G",
            "G#",
            "A",
            "A#",
            "B",
        ]

        # コード構成音のインターバル定義 (オンコード判定用)
        self.chord_intervals_dict = {
            "": [0, 4, 7],
            "m": [0, 3, 7],
            "M7": [0, 4, 7, 11],
            "m7": [0, 3, 7, 10],
            "7": [0, 4, 7, 10],
            "dim": [0, 3, 6],
            "dim7": [0, 3, 6, 9],
            "m7b5": [0, 3, 6, 10],
            "aug": [0, 4, 8],
            "sus4": [0, 5, 7],
            "sus2": [0, 2, 7],
            "6": [0, 4, 7, 9],
            "m6": [0, 3, 7, 9],
            "mM7": [0, 3, 7, 11],
        }

        self._init_model()

    def _init_model(self) -> None:
        try:
            self.model, self.mean, self.std, self.vocab = load_btc_model(
                device=self.device, voca_large=True
            )
            self.is_ready = True
        except Exception as e:
            print(
                f"[Warning: BTCChord] BTC モデルの初期化に失敗しました。フォールバックを使用します: {e}"
            )
            self.is_ready = False

    def analyze(
        self, signals: dict[str, AudioSignal], params: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        if not self.is_ready or self.model is None:
            print(
                "[Strategy: BTCChord] BTCモデルが利用できないため、物理ルールベースHMMにフォールバックします。"
            )
            from analyzer.strategy.ChordEstimationStrategy import (
                ChordEstimationStrategy,
            )

            fallback_strat = ChordEstimationStrategy(engine="heuristic")
            return fallback_strat.analyze(signals, params)

        # 1. 解析対象シグナルの選定
        # 伴奏楽器（ピアノ、ギター等）が分離された target_other が最適
        signal = None
        has_bass = "target_bass" in signals
        if "target_other" in signals:
            print(
                "[Strategy: BTCChord] 音源分離 'target_other' を伴奏特徴抽出に使用します。"
            )
            signal = signals["target_other"]
        elif "target_harmonic" in signals:
            signal = signals["target_harmonic"]
            print("[Strategy: BTCChord] 'target_harmonic' を特徴抽出に使用します。")
        elif "target" in signals:
            signal = signals["target"]
            print("[Strategy: BTCChord] オリジナル 'target' を特徴抽出に使用します。")

        if signal is None or len(signal.data) == 0:
            return {"status": "error", "message": "No audio signal available."}

        print(
            f"[Strategy: BTCChord] SOTA BTC Transformer による深層学習コード進行推定中 (デバイス: {self.device})..."
        )

        orig_sr = signal.sample_rate
        y_orig = signal.data

        # 2. リズムセクションによる高精度ビート検出
        hop_length_beat = 512
        if "target_drums" in signals and "target_bass" in signals:
            beat_audio = signals["target_drums"].data + signals["target_bass"].data
            beat_sr = signals["target_drums"].sample_rate
        elif "target_drums" in signals:
            beat_audio = signals["target_drums"].data
            beat_sr = signals["target_drums"].sample_rate
        elif "target" in signals:
            beat_audio = signals["target"].data
            beat_sr = signals["target"].sample_rate
        else:
            beat_audio = y_orig
            beat_sr = orig_sr

        beat_times = shared_beats(params)
        if beat_times is not None:
            tempo = tempo_from_beats(beat_times)
        else:
            tempo, beat_frames = librosa.beat.beat_track(
                y=beat_audio, sr=beat_sr, hop_length=hop_length_beat, start_bpm=100.0
            )
            beat_times = librosa.frames_to_time(
                np.asarray(beat_frames), sr=beat_sr, hop_length=hop_length_beat
            )
        n_beats = len(beat_times)

        # 3. BTC Transformer によるフレーム単位推論
        # 伴奏と元の音源を、窓の位置と高さを変えて推定した結果を平均する
        total_duration = float(len(y_orig) / orig_sr)
        probs_all = chord_probabilities(
            self.model,
            self.mean,
            self.std,
            ensemble_inputs(signals, signal),
            self.device,
        )

        # 4. 拍ごとのベース音 (オンコード判定用)
        beat_bass_pitches: list[int | None] = [None] * n_beats
        if has_bass:
            bass = signals["target_bass"]
            try:
                beat_bass_pitches = beat_bass_notes(
                    bass.data, bass.sample_rate, beat_times, total_duration
                )
            except Exception as e:
                print(f"[Warning: BTCChord] ベース音の推定に失敗しました: {e}")

        # 5. 【ビート同期プーリング (Beat-synchronous Pooling)】
        # 各ビート区間のフレーム事後確率を平均し、最も確信度の高いコードを選択
        beat_chord_info: list[dict[str, Any]] = []
        pooled = pool_by_beat(probs_all, beat_times, n_beats, total_duration)

        for b_idx in range(n_beats):
            beat_probs = pooled[b_idx]  # (170,)

            # N (No Chord) の確率が高すぎる場合でも、音楽が鳴っていれば第2候補を採用
            best_idx = int(np.argmax(beat_probs))
            if best_idx == 169:  # N
                sorted_indices = np.argsort(beat_probs)[::-1]
                # 有意なコード（トップ2が確信度15%以上）があれば採用
                if beat_probs[sorted_indices[1]] > 0.12:
                    best_idx = int(sorted_indices[1])

            chord_meta = self.vocab.get(
                best_idx, {"chord": "N", "root": None, "suffix": "", "triad": "none"}
            )
            raw_chord = chord_meta["chord"]
            root_name = chord_meta.get("root")
            root_pitch = chord_meta.get("root_pitch")
            _suffix = chord_meta.get("suffix", "")

            # ベース音との照合によるオンコード（分数コード）合成
            bass_p = (
                beat_bass_pitches[b_idx] if b_idx < len(beat_bass_pitches) else None
            )

            if (
                raw_chord not in ["N", "X"]
                and root_pitch is not None
                and bass_p is not None
                and bass_p != root_pitch
            ):
                bass_name = self.pitch_classes[bass_p]
                slash_name = f"{raw_chord}/{bass_name}"
                beat_chord_info.append(
                    {
                        "chord": slash_name,
                        "root": root_name,
                        "bass": bass_name,
                        "is_slash": True,
                        "base_chord": raw_chord,
                    }
                )
            else:
                beat_chord_info.append(
                    {
                        "chord": raw_chord,
                        "root": root_name or "N",
                        "bass": root_name or "N",
                        "is_slash": False,
                        "base_chord": raw_chord,
                    }
                )

        # 6. 時間平滑化ポストプロセッシング (1拍のみの孤立ノイズ除去)
        if len(beat_chord_info) >= 3:
            for i in range(1, len(beat_chord_info) - 1):
                prev_c = beat_chord_info[i - 1]["chord"]
                next_c = beat_chord_info[i + 1]["chord"]
                curr_c = beat_chord_info[i]["chord"]
                if prev_c == next_c and curr_c != prev_c:
                    beat_chord_info[i] = dict(beat_chord_info[i - 1])

        # 7. 連続区間の圧縮 (0.0秒から末尾まで完全カバレッジ)
        chords_sequence: list[dict[str, Any]] = []
        if len(beat_chord_info) > 0:
            cur = beat_chord_info[0]
            start_time = 0.0
            for i in range(1, len(beat_chord_info)):
                if beat_chord_info[i]["chord"] != cur["chord"]:
                    chords_sequence.append(
                        {
                            "start_sec": round(float(start_time), 2),
                            "end_sec": round(float(beat_times[i]), 2),
                            "chord": cur["chord"],
                            "root": cur["root"],
                            "bass": cur["bass"],
                            "is_slash": cur["is_slash"],
                        }
                    )
                    cur = beat_chord_info[i]
                    start_time = beat_times[i]

            chords_sequence.append(
                {
                    "start_sec": round(float(start_time), 2),
                    "end_sec": round(total_duration, 2),
                    "chord": cur["chord"],
                    "root": cur["root"],
                    "bass": cur["bass"],
                    "is_slash": cur["is_slash"],
                }
            )

            # 楽曲冒頭の極小スパン (0.35秒未満の立ち上がり過渡ノイズ) があれば直後の安定コードにマージ
            if (
                len(chords_sequence) > 1
                and (chords_sequence[0]["end_sec"] - chords_sequence[0]["start_sec"])
                < 0.35
            ):
                chords_sequence[1]["start_sec"] = 0.0
                chords_sequence.pop(0)

        # もし最初が "N" で曲全体が埋まっている場合の安全フォールバック
        all_n = all(c["chord"] in ["N", "X"] for c in chords_sequence)
        if all_n and len(signals) > 0:
            print(
                "[Warning: BTCChord] BTC出力が全てNとなったため、物理ルールベースHMMにフォールバックします。"
            )
            from analyzer.strategy.ChordEstimationStrategy import (
                ChordEstimationStrategy,
            )

            fallback_strat = ChordEstimationStrategy(engine="heuristic")
            return fallback_strat.analyze(signals, params)

        return {
            "status": "success",
            "tempo": round(float(np.atleast_1d(tempo)[0]), 1),
            "chords": chords_sequence,
        }

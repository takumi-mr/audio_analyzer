import itertools
from typing import Any

import librosa
import numpy as np

from analyzer.beat_grid import shared_beats, shared_downbeats
from analyzer.IAnalysisStrategy import IAnalysisStrategy
from analyzer.key_segments import tonics_at
from analyzer.strategy.ChorusDetectionBeatSSMStrategy import (
    ChorusDetectionBeatSSMStrategy,
)
from model.AudioSignal import AudioSignal

_SR = 22050
_HOP = 512

# 以下の値は、正解のある20曲で決めた (README「市販曲でのサビ検出」)
_LENGTHS_SEC = (12, 16, 20, 24, 28, 32, 38)  # サビ1回の長さの候補
_MIN_BEATS = 12
_MAX_REPEATS = 5  # 1つの組に含める区間の上限
_CHORD_WEIGHT = 0.35  # 繰り返しの判定での和音の重み。残りは音色
_MIN_SIMILARITY = 1.5  # 繰り返しとみなす類似度 (曲全体に対する標準偏差の単位)
_RELATIVE_SIMILARITY = 0.75  # 最も似た区間に対する比
_LOUDNESS_WEIGHTS = {  # 盛り上がり
    "full": 0.20,
    "vocal": 0.10,
    "other": 0.20,
    "drums": 0.30,
    "brightness": 0.10,
    "onset": 0.10,
}
_TYPICAL_COVERAGE = 0.3  # 曲の中でサビが占める割合の目安
_TRANSPOSED_SIMILARITY = 2.5  # 別の調の区間を同じサビとみなす類似度 (標準偏差の単位)


class ChorusDetectionRepeatStrategy(IAnalysisStrategy):
    """
    「曲の別の場所でも繰り返され、周りより盛り上がる区間の組」をサビとする検出戦略。

    小節頭から始まる区間を候補に、よく似た区間を集めて組を作り、盛り上がりの差、
    歌の有無、回数、位置から最も高い点の組を選ぶ。拍ごとに判定する方式と違い、
    盛り上がっているだけのAメロや間奏を拾いにくい。

    転調する曲 (key_segments が共有されている場合) では、選んだ組と別の調にある
    区間も高さをそろえて比べ、よく似ていればサビに加える。

    小節頭が共有されていないときと、候補を作れない短い曲では
    ChorusDetectionBeatSSMStrategy の結果を使う。
    サビのない曲でも、最もサビらしい組を返す。
    """

    def analyze(
        self, signals: dict[str, AudioSignal], params: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        target = signals.get("target") or next(iter(signals.values()), None)
        if target is None or len(target.data) == 0:
            return {"status": "error", "message": "No audio signal available."}

        print("[Strategy: ChorusRepeat] 繰り返される区間からサビを検出中...")
        duration = len(target.data) / target.sample_rate
        beats, downbeats = shared_beats(params), shared_downbeats(params)
        sections: list[dict[str, float]] = []
        if beats is not None and downbeats is not None:
            beats = beats[beats < duration]
            bars = self._bar_starts(beats, downbeats)
            tonics = tonics_at(params, beats)
            sections = self._detect(signals, target, beats, bars, duration, tonics)
        method = "repeated_sections"
        if not sections:
            print(
                "[Strategy: ChorusRepeat] 小節頭がないか曲が短いため、拍ごとの判定で代替します。"
            )
            fallback = ChorusDetectionBeatSSMStrategy().analyze(signals, params)
            sections = fallback.get("chorus_sections_beat_ssm", [])
            method = "beat_ssm_fallback"
        return {
            "status": "success",
            "chorus_sections_repeat": sections,
            "chorus_method_repeat": method,
        }

    @staticmethod
    def _bar_starts(beats: np.ndarray, downbeats: np.ndarray) -> np.ndarray:
        """小節頭にあたる拍の番号"""
        marks = np.unique(np.abs(beats[:, None] - downbeats[None, :]).argmin(axis=0))
        bars = [0]
        for mark in marks:
            while mark - bars[-1] > 6:  # 小節頭が抜けた所は4拍ごとに補う
                bars.append(bars[-1] + 4)
            if mark > bars[-1]:
                bars.append(int(mark))
        return np.array(bars)

    def _detect(
        self,
        signals: dict[str, AudioSignal],
        target: AudioSignal,
        beats: np.ndarray,
        bars: np.ndarray,
        duration: float,
        tonics: np.ndarray | None = None,
    ) -> list[dict[str, float]]:
        n = len(beats)
        if n < 3 * _MIN_BEATS:
            return []
        similarity, loudness, singing, aligned = self._features(
            signals, target, beats, duration, tonics
        )
        diagonal = self._diagonal_sums(similarity)
        loud_sum = np.concatenate([[0.0], np.cumsum(loudness)])
        sing_sum = np.concatenate([[0.0], np.cumsum(singing)])

        beat_sec = float(np.median(np.diff(beats)))
        best_score, best_starts, best_length = -np.inf, [], 0
        for length in sorted({round(s / beat_sec / 4) * 4 for s in _LENGTHS_SEC}):
            starts = bars[bars + length <= n]
            if length < _MIN_BEATS or length > n // 3 or len(starts) == 0:
                continue
            ends = starts + length
            apart = np.abs(starts[:, None] - starts[None, :]) >= length
            if not np.any(apart):
                continue
            match = (
                diagonal[np.ix_(ends, ends)] - diagonal[np.ix_(starts, starts)]
            ) / length
            match = (match - match[apart].mean()) / (match[apart].std() + 1e-8)
            loud = (loud_sum[ends] - loud_sum[starts]) / length
            sing = (sing_sum[ends] - sing_sum[starts]) / length

            for i in range(len(starts)):
                repeats = self._repeats(np.where(apart[i], match[i], -np.inf), apart)
                if not repeats:
                    continue
                group = [i, *repeats]
                size = len(group) * length
                inside = float(np.mean(loud[group]))
                outside = (loud_sum[n] - inside * size) / max(1, n - size)
                score = (
                    2.0 * (inside - outside)
                    + 0.2 * float(np.mean(match[i][repeats]))
                    + 1.0 * float(np.mean(sing[group]))
                    + 0.5 * float(np.mean(starts[group])) / n
                    - abs(size / n - _TYPICAL_COVERAGE)
                    - 0.5 * (len(group) == 2)
                )
                if score > best_score:
                    best_score, best_length = score, length
                    best_starts = sorted(int(starts[g]) for g in group)

        if tonics is not None and aligned is not None and best_starts:
            best_starts = sorted(
                best_starts
                + self._transposed_repeats(
                    aligned, tonics, bars, best_starts, best_length
                )
            )

        edges = np.append(beats, duration)
        sections: list[dict[str, float]] = []
        for start in best_starts:
            start_sec = round(float(edges[start]), 2)
            end_sec = round(float(edges[start + best_length]), 2)
            if sections and start_sec - sections[-1]["end_sec"] < 1.0:
                sections[-1]["end_sec"] = end_sec  # 続けて歌われるサビは1つにする
            else:
                sections.append({"start_sec": start_sec, "end_sec": end_sec})
        return sections

    @staticmethod
    def _diagonal_sums(similarity: np.ndarray) -> np.ndarray:
        """対角線に沿った累積和。区間どうしの平均類似度をすぐに求められる"""
        n = len(similarity)
        sums = np.zeros((n + 1, n + 1))
        for i in range(n):
            sums[i + 1, 1:] = sums[i, :-1] + similarity[i]
        return sums

    def _transposed_repeats(
        self,
        aligned: np.ndarray,
        tonics: np.ndarray,
        bars: np.ndarray,
        group: list[int],
        length: int,
    ) -> list[int]:
        """
        選んだ組と別の調にある区間から、高さをそろえると組によく似たものを返す。
        同じ調の区間は組を選ぶ段階で比べ終えているので、ここでは加えない。
        """
        starts = bars[bars + length <= len(aligned)]
        ends = starts + length
        sums = self._diagonal_sums(aligned)
        match = (sums[np.ix_(ends, ends)] - sums[np.ix_(starts, starts)]) / length
        apart = np.abs(starts[:, None] - starts[None, :]) >= length
        match = (match - match[apart].mean()) / (match[apart].std() + 1e-8)

        members = np.flatnonzero(np.isin(starts, group))
        keys = np.array([np.bincount(tonics[s : s + length]).argmax() for s in starts])
        usable = apart[:, members].all(axis=1) & ~np.isin(keys, keys[members])
        score = np.where(usable, match[:, members].mean(axis=1), -np.inf)
        found: list[int] = []
        while score.max() >= _TRANSPOSED_SIMILARITY:
            j = int(score.argmax())
            found.append(int(starts[j]))
            score[~apart[j]] = -np.inf
        return found

    @staticmethod
    def _repeats(match: np.ndarray, apart: np.ndarray) -> list[int]:
        """似た順に、互いに重ならない区間を選ぶ"""
        threshold = max(_MIN_SIMILARITY, _RELATIVE_SIMILARITY * float(match.max()))
        remaining = match.copy()
        repeats: list[int] = []
        while len(repeats) < _MAX_REPEATS - 1:
            j = int(remaining.argmax())
            if remaining[j] < threshold:
                break
            repeats.append(j)
            remaining[~apart[j]] = -np.inf
        return repeats

    @staticmethod
    def _features(
        signals: dict[str, AudioSignal],
        target: AudioSignal,
        beats: np.ndarray,
        duration: float,
        tonics: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray | None]:
        """
        拍どうしの類似度、拍ごとの盛り上がり、拍ごとの歌の有無、
        調の高さをそろえた類似度 (tonics がなければ None)
        """

        def load(signal: AudioSignal) -> np.ndarray:
            return librosa.resample(
                signal.data, orig_sr=signal.sample_rate, target_sr=_SR
            )

        mix = load(target)
        # 分離していない音源では、足りないステムの代わりに元の音を使う
        stems = {
            name: load(signals[f"target_{name}"])
            if f"target_{name}" in signals
            else None
            for name in ("vocal", "drums", "bass", "other")
        }
        vocal = mix if stems["vocal"] is None else stems["vocal"]
        drums = mix if stems["drums"] is None else stems["drums"]
        other = mix if stems["other"] is None else stems["other"]
        backing = other if stems["bass"] is None else other + stems["bass"]

        edges = np.append(
            librosa.time_to_frames(beats, sr=_SR, hop_length=_HOP),
            int(duration * _SR / _HOP),
        )

        def per_beat(frames: np.ndarray) -> np.ndarray:
            frames = np.atleast_2d(frames)
            last = frames.shape[1] - 1
            return np.stack(
                [
                    frames[:, min(a, last) : max(a + 1, b)].mean(axis=1)
                    for a, b in itertools.pairwise(edges)
                ],
                axis=1,
            )

        def level(y: np.ndarray) -> np.ndarray:
            power = librosa.feature.rms(y=y, hop_length=_HOP)[0] ** 2
            return np.sqrt(per_beat(power)[0])

        def log_level(y: np.ndarray) -> np.ndarray:
            value = level(y)
            return np.log10(value + 1e-3 * value.max() + 1e-8)

        def standardize(x: np.ndarray) -> np.ndarray:
            return (x - x.mean(axis=-1, keepdims=True)) / (
                x.std(axis=-1, keepdims=True) + 1e-8
            )

        def unit(x: np.ndarray) -> np.ndarray:
            return x / (np.linalg.norm(x, axis=0, keepdims=True) + 1e-8)

        chroma = unit(
            per_beat(librosa.feature.chroma_cqt(y=backing, sr=_SR, hop_length=_HOP))
        )
        chroma = unit(chroma - chroma.mean(axis=1, keepdims=True))
        mfcc = librosa.feature.mfcc(y=mix, sr=_SR, n_mfcc=20, hop_length=_HOP)[1:]
        timbre = unit(standardize(per_beat(mfcc)))
        similarity = _CHORD_WEIGHT * (chroma.T @ chroma) + (1 - _CHORD_WEIGHT) * (
            timbre.T @ timbre
        )

        aligned = None
        if tonics is not None:
            pitches = (np.arange(12)[:, None] + tonics[None, :]) % 12
            aligned = np.zeros_like(similarity)
            for y in (backing, vocal):  # 和音と歌のメロディを同じ重みで比べる
                tones = unit(
                    per_beat(librosa.feature.chroma_cqt(y=y, sr=_SR, hop_length=_HOP))
                )
                tones = np.take_along_axis(tones, pitches, axis=0)
                tones = unit(tones - tones.mean(axis=1, keepdims=True))
                aligned += 0.5 * (tones.T @ tones)

        centroid = librosa.feature.spectral_centroid(y=mix, sr=_SR, hop_length=_HOP)
        onset = librosa.onset.onset_strength(y=mix, sr=_SR, hop_length=_HOP)
        curves = {
            "full": log_level(mix),
            "vocal": log_level(vocal),
            "other": log_level(other),
            "drums": log_level(drums),
            "brightness": per_beat(centroid)[0],
            "onset": per_beat(onset)[0],
        }
        loudness = np.sum(
            [w * standardize(curves[name]) for name, w in _LOUDNESS_WEIGHTS.items()],
            axis=0,
        )
        vocal_level = level(vocal)
        singing = vocal_level > 0.15 * np.percentile(vocal_level, 95)
        return similarity, loudness, singing.astype(float), aligned

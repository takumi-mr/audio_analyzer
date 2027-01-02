"""拍ごとのベース音の推定。分数コード (オンコード) の判定に使う。"""

from collections.abc import Sequence
from typing import Any

import librosa
import numpy as np

_SAMPLE_RATE = 4000
_HOP = 64
# 約0.13秒。C1 (32.7Hz) の2周期が入る長さで、速い曲の1拍より十分短い。
# librosa.yin の既定 (2048 = 約0.5秒) では前後の拍の音が混ざる
_FRAME = 512
_QUIET_RATIO = 0.03  # 曲の大きい部分の音量に対する比。これ未満は無音とみなす
_MIN_SOUNDING = 0.25  # 拍のうち、音が鳴っている時間の下限
_MIN_SHARE = 0.5  # 鳴っている音のうち、1つの音名が占める割合の下限

_PITCH_CLASSES = ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")
_CHORD_SHARE = 0.7  # 同じコードの間で、分数コードのベースが占める拍の割合の下限
_MIN_SLASH_BEATS = 2  # 1拍だけの経過音は分数コードにしない
_DOWNBEAT_SEC = 0.07  # 拍と小節頭を同じとみなすずれ


def beat_bass_notes(
    data: np.ndarray, sample_rate: int, beat_times: np.ndarray, end_sec: float
) -> list[int | None]:
    """
    各拍で主に鳴っているベースの音名 (C=0) を返す。

    無音の拍と、1つの音名に決まらない拍は None。
    """
    beats = np.asarray(beat_times, dtype=float)
    unknown: list[int | None] = [None] * len(beats)
    if len(data) == 0 or not np.any(data):
        return unknown

    y = librosa.resample(data, orig_sr=sample_rate, target_sr=_SAMPLE_RATE)
    f0 = librosa.yin(
        y,
        fmin=float(librosa.note_to_hz("C1")),
        fmax=float(librosa.note_to_hz("C4")),
        sr=_SAMPLE_RATE,
        frame_length=_FRAME,
        hop_length=_HOP,
    )
    level = librosa.feature.rms(y=y, frame_length=_FRAME, hop_length=_HOP)[0]
    n = min(len(f0), len(level))
    midi, level = librosa.hz_to_midi(f0[:n]), level[:n]
    times = np.arange(n) * _HOP / _SAMPLE_RATE

    sounding = level > _QUIET_RATIO * np.percentile(level, 95)
    if not np.any(sounding):
        return unknown

    # 曲全体の基準ピッチのずれ (半音単位) を除いてから、音名に丸める
    phase = np.sum(level[sounding] * np.exp(2j * np.pi * midi[sounding]))
    tuning = np.angle(phase) / (2 * np.pi)
    pitch_class = np.round(midi - tuning).astype(int) % 12

    notes = unknown
    ends = np.append(beats[1:], end_sec)
    for i, (start, end) in enumerate(zip(beats, ends, strict=True)):
        in_beat = (times >= start) & (times < end)
        active = in_beat & sounding
        if not np.any(active) or active.sum() < _MIN_SOUNDING * in_beat.sum():
            continue
        # 高さの中央値では、音が変わる拍でどちらでもない音名になる。多数決で選ぶ
        votes = np.bincount(pitch_class[active], weights=level[active], minlength=12)
        if votes.max() >= _MIN_SHARE * votes.sum():
            notes[i] = int(votes.argmax())
    return notes


def add_slash_basses(
    chords: list[dict[str, Any]],
    basses: Sequence[int | None],
    beat_times: np.ndarray,
    downbeats: np.ndarray | None,
) -> None:
    """
    拍ごとのコードのうち、ベースがルート以外の音にとどまる所を分数コードに書き換える。

    経過音を拾わないよう、同じコードが続く間のベースをまとめて見る。1つに決まらない
    ときだけ、全部の拍が同じ音になっている小節を探す。小節頭が分からないときは、
    コードの始まりから4拍ずつを小節とみなす。
    """
    count = len(chords)
    bars = np.zeros(count, dtype=bool)
    if downbeats is not None:
        times = np.asarray(beat_times, dtype=float)[:count]
        gaps = np.abs(times[:, None] - downbeats[None, :]).min(axis=1)
        bars[: len(times)] = gaps < _DOWNBEAT_SEC

    def rewrite(start: int, end: int, share: float) -> bool:
        notes = [n for n in basses[start:end] if n is not None]
        if not notes:
            return False
        note = max(dict.fromkeys(notes), key=notes.count)
        held = notes.count(note)
        if held < max(_MIN_SLASH_BEATS, share * (end - start)):
            return False
        name = _PITCH_CLASSES[note]
        if name != chords[start]["root"]:
            for chord in chords[start:end]:
                chord.update(chord=f"{chord['chord']}/{name}", bass=name, is_slash=True)
        return True

    start = 0
    for end in range(1, count + 1):
        if end < count and chords[end]["chord"] == chords[start]["chord"]:
            continue
        if chords[start]["root"] in _PITCH_CLASSES and not rewrite(
            start, end, _CHORD_SHARE
        ):
            inner = range(start + 1, end)
            cuts = [
                i for i in inner if (bars[i] if bars.any() else (i - start) % 4 == 0)
            ]
            for low, high in zip([start, *cuts], [*cuts, end], strict=True):
                rewrite(low, high, 1.0)
        start = end

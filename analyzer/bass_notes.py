"""拍ごとのベース音の推定。分数コード (オンコード) の判定に使う。"""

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

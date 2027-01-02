"""BTC (コード推定モデル) を条件を変えて何度か動かし、結果を平均する補助関数。

BTC は1回だけだと、短いコードを前後のコードだと強い自信で答えることがある。
入力の音源・10秒窓の位置・高さ (移調) を変えた結果を平均すると、こうした誤りが減る。
ただし 7th などの有無は、平均すると本物まで消えやすいため、解析対象の音源だけで決める。
"""

from functools import partial
from typing import Any

import librosa
import numpy as np
import torch

from analyzer.parallel import run_parallel
from model.AudioSignal import AudioSignal

SAMPLE_RATE = 22050
HOP_LENGTH = 2048
FRAME_SEC = HOP_LENGTH / SAMPLE_RATE

_WINDOW_SEC = 10
_WINDOW_FRAMES = 108
_BINS = 144
_BINS_PER_SEMITONE = 2
_CHORD_CLASSES = 168  # 12音 × 14種類。残りの2つは X (不明) と N (コードなし)
_QUALITIES = 14
# 14種類 (model/btc/btc_loader.py の QUALITY_LIST の順) を、土台の三和音でまとめた番号
_TRIAD_GROUPS = np.array([0, 1, 2, 3, 0, 1, 0, 0, 1, 1, 2, 2, 4, 5])
# 演奏中の区間が X / N に偏るのを抑える
_NO_CHORD_PENALTY = 6.0
# 何半音ずらして推定するか。結果は元の高さに戻して平均する
_SEMITONE_SHIFTS = (0, -1, 1, -2, 2)
# 窓の開始位置 (秒)。窓の端は前後の文脈が足りないため、半分ずらした窓と重ねる
_WINDOW_OFFSETS = (0, -_WINDOW_SEC // 2)
_BATCH_SIZE = 32


def ensemble_inputs(
    signals: dict[str, AudioSignal], signal: AudioSignal
) -> list[AudioSignal]:
    """解析対象 `signal` に、元の音源 `target` があれば加える。"""
    target = signals.get("target")
    if target is None or target is signal or len(target.data) == 0:
        return [signal]
    return [signal, target]


def chord_probabilities(
    model: Any,
    mean: float,
    std: float,
    inputs: list[AudioSignal],
    device: torch.device,
) -> np.ndarray:
    """フレーム (`FRAME_SEC` 間隔) ごとのコードの確率 (frames, 170) を返す。

    ルートと三和音は全入力の平均で、7th などの有無は先頭の入力だけで決める。
    """
    audio = [_resample(signal) for signal in inputs]
    n_frames = len(audio[0]) // HOP_LENGTH + 1
    times = np.arange(n_frames) * FRAME_SEC

    total = np.zeros((n_frames, _CHORD_CLASSES + 2))
    quality_total = np.zeros_like(total)
    total_weight = np.zeros((n_frames, 1))
    quality_weight = np.zeros((n_frames, 1))
    for index, y in enumerate(audio):
        for offset in _WINDOW_OFFSETS:
            features = (_log_cqt_windows(y, offset) - mean) / std
            by_shift = [
                _predict_shifted(model, features, shift, device)
                for shift in _SEMITONE_SHIFTS
            ]
            window_times = (
                np.arange(len(features))[:, np.newaxis] * _WINDOW_SEC
                + offset
                + np.arange(_WINDOW_FRAMES) * FRAME_SEC
            ).ravel()
            right = np.clip(
                np.searchsorted(window_times, times), 1, len(window_times) - 1
            )
            left = right - 1
            ratio = np.clip(
                (times - window_times[left])
                / (window_times[right] - window_times[left]),
                0.0,
                1.0,
            )[:, np.newaxis]
            # 窓の中央ほど信頼する
            position = (times - offset) % _WINDOW_SEC
            weight = (np.minimum(position, _WINDOW_SEC - position) + 0.3)[:, np.newaxis]

            def align(log_probs: np.ndarray, left=left, right=right, ratio=ratio):
                return log_probs[left] * (1 - ratio) + log_probs[right] * ratio

            total += align(np.mean(by_shift, axis=0)) * weight
            total_weight += weight
            if index == 0:
                unshifted = by_shift[_SEMITONE_SHIFTS.index(0)]
                quality_total += align(unshifted) * weight
                quality_weight += weight

    return _combine_qualities(
        _softmax(total / total_weight), _softmax(quality_total / quality_weight)
    )


def pool_by_beat(
    probs: np.ndarray, beat_times: np.ndarray, n_beats: int, total_duration: float
) -> np.ndarray:
    """拍ごとに確率を平均し、(n_beats, 170) で返す。"""
    frame_times = np.arange(len(probs)) * FRAME_SEC
    pooled = np.zeros((n_beats, probs.shape[1]), dtype=np.float32)
    for i in range(n_beats):
        start = beat_times[i]
        end = beat_times[i + 1] if i + 1 < len(beat_times) else total_duration
        mask = (frame_times >= start) & (frame_times < end)
        if np.any(mask):
            pooled[i] = probs[mask].mean(axis=0)
        else:
            pooled[i] = probs[min(round(start / FRAME_SEC), len(probs) - 1)]
    return pooled


def _softmax(log_probs: np.ndarray) -> np.ndarray:
    probs = np.exp(log_probs - log_probs.max(axis=1, keepdims=True))
    return probs / probs.sum(axis=1, keepdims=True)


def _combine_qualities(probs: np.ndarray, quality_probs: np.ndarray) -> np.ndarray:
    """ルートと三和音の確率は `probs`、その中の内訳は `quality_probs` に従わせる。"""
    chords = probs[:, :_CHORD_CLASSES].reshape(-1, 12, _QUALITIES)
    details = quality_probs[:, :_CHORD_CLASSES].reshape(-1, 12, _QUALITIES) + 1e-9
    combined = np.zeros_like(chords)
    for group in np.unique(_TRIAD_GROUPS):
        members = _TRIAD_GROUPS == group
        detail = details[:, :, members]
        combined[:, :, members] = (
            chords[:, :, members].sum(axis=2, keepdims=True)
            * detail
            / detail.sum(axis=2, keepdims=True)
        )
    result = probs.astype(np.float32)
    result[:, :_CHORD_CLASSES] = combined.reshape(-1, _CHORD_CLASSES)
    return result


def _resample(signal: AudioSignal) -> np.ndarray:
    if signal.sample_rate == SAMPLE_RATE:
        return signal.data
    return librosa.resample(
        signal.data, orig_sr=signal.sample_rate, target_sr=SAMPLE_RATE
    )


def _log_cqt_windows(y: np.ndarray, offset: int) -> np.ndarray:
    """10秒ごとに区切った対数 CQT (windows, 108, 144)。"""
    y = np.concatenate([np.zeros(-offset * SAMPLE_RATE, dtype=y.dtype), y])
    size = _WINDOW_SEC * SAMPLE_RATE

    def window(start: int) -> np.ndarray:
        segment = y[start : start + size]
        segment = np.pad(segment, (0, size - len(segment)))
        cqt = librosa.cqt(
            segment,
            sr=SAMPLE_RATE,
            n_bins=_BINS,
            bins_per_octave=12 * _BINS_PER_SEMITONE,
            hop_length=HOP_LENGTH,
        )
        return np.log(np.abs(cqt[:, :_WINDOW_FRAMES]) + 1e-6).T

    windows = run_parallel(partial(window, start) for start in range(0, len(y), size))
    return np.stack(windows).astype(np.float32)


def _predict_shifted(
    model: Any, features: np.ndarray, shift: int, device: torch.device
) -> np.ndarray:
    """`shift` 半音ずらして推定し、元の高さに戻した対数確率 (frames, 170)。"""
    bins = shift * _BINS_PER_SEMITONE
    shifted = np.roll(features, bins, axis=2)
    if bins > 0:
        shifted[:, :, :bins] = features[:, :, :1]
    elif bins < 0:
        shifted[:, :, bins:] = features[:, :, -1:]

    outputs = []
    with torch.no_grad():
        for start in range(0, len(shifted), _BATCH_SIZE):
            batch = torch.tensor(
                shifted[start : start + _BATCH_SIZE],
                dtype=torch.float32,
                device=device,
            )
            logits = model(batch)
            logits[..., _CHORD_CLASSES:] -= _NO_CHORD_PENALTY
            outputs.append(torch.log_softmax(logits, dim=-1).cpu().numpy())
    log_probs = np.concatenate(outputs).reshape(-1, _CHORD_CLASSES + 2)

    chords = log_probs[:, :_CHORD_CLASSES].reshape(-1, 12, _QUALITIES)
    log_probs[:, :_CHORD_CLASSES] = np.roll(chords, -shift, axis=1).reshape(
        -1, _CHORD_CLASSES
    )
    return log_probs

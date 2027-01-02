"""
HPSS (打楽器成分と調波成分の分離) を、時間方向に分けて並列に計算する補助関数。

librosa の HPSS は1スレッドの中央値フィルターに時間の大半を使う。中央値は前後
15フレームだけで決まるため、その分を重ねて分ければ、結果は librosa と完全に一致する。
"""

from functools import partial

import librosa
import numpy as np

from analyzer.parallel import run_parallel

_KERNEL = 31  # librosa の既定の kernel_size
_CHUNK = 512


def hpss(spec: np.ndarray, margin: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
    """librosa.decompose.hpss と同じ (調波成分, 打楽器成分) を返す"""
    count = spec.shape[1]
    pad = _KERNEL // 2

    def separate(start: int) -> list[np.ndarray]:
        low, end = max(0, start - pad), min(count, start + _CHUNK)
        part = spec[:, low : min(count, end + pad)]
        return [
            x[:, start - low : end - low]
            for x in librosa.decompose.hpss(part, kernel_size=_KERNEL, margin=margin)
        ]

    starts = range(0, max(count, 1), _CHUNK)
    parts = run_parallel(partial(separate, start) for start in starts)
    harmonic, percussive = zip(*parts, strict=True)
    return np.concatenate(harmonic, axis=1), np.concatenate(percussive, axis=1)


def _to_audio(spec: np.ndarray, y: np.ndarray) -> np.ndarray:
    return librosa.istft(spec, dtype=y.dtype, length=len(y))


def harmonic_audio(y: np.ndarray, margin: float = 1.0) -> np.ndarray:
    return _to_audio(hpss(librosa.stft(y), margin)[0], y)


def percussive_audio(y: np.ndarray, margin: float = 1.0) -> np.ndarray:
    return _to_audio(hpss(librosa.stft(y), margin)[1], y)

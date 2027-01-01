"""解析戦略どうしで共有する拍 (beat_times) と小節頭 (downbeat_times) の補助関数。

拍の検出器が結果に入れた値は AudioAnalyzer.process_multi を通じて後続の戦略へ
params として渡る。共有された拍がなければ、各戦略は従来どおり自前で検出する。
"""

from typing import Any

import numpy as np

MIN_BEATS = 8


def shared_beats(params: dict[str, Any] | None) -> np.ndarray | None:
    beats = np.asarray((params or {}).get("beat_times") or [], dtype=float)
    return beats if len(beats) >= MIN_BEATS else None


def shared_downbeats(params: dict[str, Any] | None) -> np.ndarray | None:
    downbeats = np.asarray((params or {}).get("downbeat_times") or [], dtype=float)
    return downbeats if len(downbeats) >= 2 else None


def tempo_from_beats(beats: np.ndarray) -> float:
    """拍の時刻は20ms刻みなので、中央値に近い間隔だけを平均して刻みの誤差を均す"""
    intervals = np.diff(beats)
    if len(intervals) == 0:
        return 0.0
    median = np.median(intervals)
    typical = intervals[np.abs(intervals - median) <= 0.2 * median]
    return float(60.0 / np.mean(typical))


def beats_per_bar(beats: np.ndarray, downbeats: np.ndarray) -> int | None:
    """小節頭どうしの間に入る拍数の最頻値"""
    if len(beats) == 0 or len(downbeats) < 2:
        return None
    index = np.abs(beats[:, None] - downbeats[None, :]).argmin(axis=0)
    counts = np.diff(index)
    counts = counts[counts > 0]
    return int(np.bincount(counts).argmax()) if len(counts) else None

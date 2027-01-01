"""解析戦略どうしで共有する拍 (beat_times) と小節頭 (downbeat_times) の補助関数。

拍の検出器が結果に入れた値は AudioAnalyzer.process_multi を通じて後続の戦略へ
params として渡る。共有された拍がなければ、各戦略は従来どおり自前で検出する。
"""

from collections.abc import Callable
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


# ------------------------------------------------ 倍・半分に切り替わった拍の修正

# 拍の数え方の違いとみなす、2の累乗からのずれ (log2)。これより遠い変化は
# 本物のテンポチェンジとして扱い、直さない
_OCTAVE_TOLERANCE = 0.12
_MAX_FILL = 4  # 抜けた拍を補う上限 (間隔が拍の何倍まで)。長い休止は埋めない


def regularize_beats(
    beats: np.ndarray, downbeats: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """
    途中で倍・半分に切り替わった拍、二重検出、短い抜けを直し、数え方を曲全体でそろえる。

    検出された拍とその間を等分した点を候補に、間隔が拍の周期に合う並びを
    動的計画法で選ぶ。検出された拍の時刻そのものは動かさない。
    """
    beats = np.unique(np.asarray(beats, dtype=float))
    downbeats = np.unique(np.asarray(downbeats, dtype=float))
    if len(beats) < MIN_BEATS:
        return beats, downbeats

    gaps = np.diff(beats)
    periods = _local_periods(gaps, _main_period(gaps))
    times, rewards, targets = [], [], []
    for i, beat in enumerate(beats):
        on_bar = len(downbeats) > 0 and np.abs(downbeats - beat).min() < 0.03
        times.append(beat)
        rewards.append(1.5 if on_bar else 1.0)
        targets.append(periods[min(i, len(gaps) - 1)])
        if i < len(gaps):
            parts = round(gaps[i] / periods[i])
            if 2 <= parts <= _MAX_FILL:
                for k in range(1, parts):
                    times.append(beat + gaps[i] * k / parts)
                    rewards.append(-0.1)
                    targets.append(periods[i])
    grid_times = np.array(times)

    def penalty(j: int, i: np.ndarray) -> np.ndarray:
        ratio = (grid_times[j] - grid_times[i]) / targets[j]
        cost = 10.0 * np.log(ratio) ** 2
        # 長い休止をはさんでも、その前後の拍を残せるよう上限を設ける
        return np.where(ratio > 1, np.minimum(cost, 5.0), cost)

    kept = _best_chain(grid_times, np.array(rewards), penalty)
    grid = grid_times[kept]
    return grid, _regularize_downbeats(grid, downbeats)


def _main_period(gaps: np.ndarray) -> float:
    """曲の中で最も長い時間を占める拍の間隔"""
    logs = np.log2(gaps)
    weight = [gaps[np.abs(logs - x) < 0.1].sum() for x in logs]
    center = logs[int(np.argmax(weight))]
    return float(np.median(gaps[np.abs(logs - center) < 0.1]))


def _local_periods(gaps: np.ndarray, main: float, radius: int = 8) -> np.ndarray:
    """各位置での拍の周期。倍・半分の違いは main の側へ折り返す"""
    octave = np.log2(gaps / main)
    shift = np.round(octave)
    folded = np.where(np.abs(octave - shift) < _OCTAVE_TOLERANCE, gaps / 2**shift, gaps)
    return np.array(
        [
            np.median(folded[max(0, i - radius) : i + radius + 1])
            for i in range(len(folded))
        ]
    )


def _best_chain(
    positions: np.ndarray,
    rewards: np.ndarray,
    penalty: Callable[[int, np.ndarray], np.ndarray],
    lookback: int = 24,
) -> np.ndarray:
    """報酬の合計から、隣り合う点の間隔の罰を引いた値が最大になる並びを返す"""
    n = len(positions)
    best, previous = rewards.astype(float).copy(), np.full(n, -1)
    for j in range(1, n):
        i = np.arange(max(0, j - lookback), j)
        total = best[i] - penalty(j, i)
        k = int(np.argmax(total))
        if total[k] > 0:
            best[j] += total[k]
            previous[j] = i[k]
    chain = [int(np.argmax(best))]
    while previous[chain[-1]] >= 0:
        chain.append(int(previous[chain[-1]]))
    return np.array(chain[::-1])


def _regularize_downbeats(beats: np.ndarray, downbeats: np.ndarray) -> np.ndarray:
    """小節の長さが倍・半分になった箇所と二重検出だけを直す。変拍子はそのまま残す"""
    if len(downbeats) == 0:
        return downbeats
    index = np.abs(beats[:, None] - downbeats[None, :]).argmin(axis=0)
    near = np.abs(beats[index] - downbeats) < 0.5 * np.median(np.diff(beats))
    index = np.unique(index[near])
    if len(index) < 3:
        return beats[index]

    counts = np.diff(index)
    # 曲の中で最も長い時間を占める小節の拍数
    meter = int(np.argmax(np.bincount(counts, weights=counts)))
    points, rewards = [], []
    for i, position in enumerate(index):
        points.append(position)
        rewards.append(1.0)
        if i < len(counts) and counts[i] in (2 * meter, 4 * meter):
            filled = range(position + meter, index[i + 1], meter)
            points += filled
            rewards += [-0.1] * len(filled)
    bars = np.array(points)

    def penalty(j: int, i: np.ndarray) -> np.ndarray:
        ratio = (bars[j] - bars[i]) / meter
        cost = np.full(len(i), 0.5)
        cost[ratio == 1] = 0.0
        # 半分の小節は、続けば数え方の誤り、1つだけなら本物 (2/4など) として残す
        cost[ratio == 0.5] = 1.2
        cost[(ratio < 0.5) | (ratio == 2) | (ratio == 4)] = 2.5
        return cost

    return beats[bars[_best_chain(bars, np.array(rewards), penalty)]]

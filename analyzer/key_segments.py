"""曲の途中での転調を見つけるための補助関数。

調は 0〜23 の番号で表す。0〜11 が C〜B の長調、12〜23 が C〜B の短調。
"""

from typing import Any

import numpy as np

_PITCH_CLASSES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]

WINDOW_SEC = 20.0  # 調の点数を求める窓の長さ
HOP_SEC = 5.0

# 以下の値は、手元の22曲と、その途中から1〜3半音上げた66通りで決めた
_CHANGE_COST = 2.0
_CLOSE_KEY_COST = 2.0  # 5度違いなど、構成音が似ていて間違えやすい調への追加分
_RELATIVE_KEY_COST = 20.0  # 構成音が同じ平行調への追加分
_MIN_SEGMENT_SEC = 15.0
_REFINE_SEC = 7.0  # 転調の位置を合わせ直す範囲。前後の境界と入れ替わらない幅にする


def scale_tonic(key: int) -> int:
    """構成音が同じ長調の主音。Aマイナーなら C (0)"""
    return key if key < 12 else (key - 9) % 12


def _change_costs() -> np.ndarray:
    costs = np.full((24, 24), _CHANGE_COST)
    for a in range(24):
        for b in range(24):
            distance = (scale_tonic(a) - scale_tonic(b)) % 12
            if a == b:
                costs[a, b] = 0.0
            elif distance == 0:
                costs[a, b] += _RELATIVE_KEY_COST
            elif distance in (5, 7):
                costs[a, b] += _CLOSE_KEY_COST
    return costs


def track_keys(scores: np.ndarray, duration: float) -> list[tuple[float, float, int]]:
    """HOP_SEC ごとの24調の点数 (窓の数, 24) から、(開始秒, 終了秒, 調) を求める"""
    costs = _change_costs()
    total = scores[0].copy()
    origins = []
    for row in scores[1:]:
        candidates = total[:, None] - costs
        origins.append(candidates.argmax(axis=0))
        total = candidates.max(axis=0) + row
    path = [int(total.argmax())]
    for origin in reversed(origins):
        path.append(int(origin[path[-1]]))
    path.reverse()

    # 区間は [先頭の窓の番号, 調]
    segments = [[i, k] for i, k in enumerate(path) if i == 0 or k != path[i - 1]]
    while len(segments) > 1:
        edges = [start for start, _ in segments] + [len(path)]
        # 平行調の入れ替わりは転調ではないので、合計点の高いほうにまとめる
        same = next(
            (
                i
                for i in range(1, len(segments))
                if scale_tonic(segments[i][1]) == scale_tonic(segments[i - 1][1])
            ),
            None,
        )
        if same is not None:
            whole = scores[edges[same - 1] : edges[same + 1]].sum(axis=0)
            pair = (segments[same - 1][1], segments[same][1])
            segments[same - 1][1] = max(pair, key=lambda k: whole[k])
            del segments[same]
            continue
        # 曲の終わりの余韻などで生じる短い区間は、隣の区間に含める
        seconds = [min(e * HOP_SEC, duration) for e in edges]
        lengths = np.diff(seconds)
        shortest = int(lengths.argmin())
        if lengths[shortest] >= _MIN_SEGMENT_SEC:
            break
        del segments[shortest]
        segments[0][0] = 0
    starts = [start * HOP_SEC for start, _ in segments]
    ends = [*starts[1:], duration]
    return [(a, b, k) for a, b, (_, k) in zip(starts, ends, segments, strict=True)]


def refine_boundary(
    boundary: float,
    chords: list[tuple[float, float, np.ndarray]],
    before: int,
    after: int,
) -> float:
    """
    転調の位置を、前後のコードが最もよく説明できるコードの変わり目に合わせる。
    chords は (開始秒, 終了秒, 24調への適合度)。
    """
    low, high = boundary - _REFINE_SEC, boundary + _REFINE_SEC
    near = [
        (start, min(end, high) - max(start, low), fit[after] - fit[before])
        for start, end, fit in chords
        if end > low and start < high
    ]
    options = [start for start, _, _ in near if start >= low]
    if not options:
        return boundary

    def support(at: float) -> float:
        return sum(d * length * (1 if s >= at else -1) for s, length, d in near)

    return max(options, key=lambda at: (round(support(at), 6), -abs(at - boundary)))


def tonics_at(params: dict[str, Any] | None, times: np.ndarray) -> np.ndarray | None:
    """
    共有された key_segments から、各時刻の調の主音 (長調に読み替えた番号) を求める。
    転調しない曲と、key_segments がないときは None を返す。
    """
    segments = (params or {}).get("key_segments") or []
    if len(segments) < 2:
        return None
    tonics = np.zeros(len(times), dtype=int)
    for segment in segments:
        name, mode = segment["key"].split()
        key = _PITCH_CLASSES.index(name) + (0 if mode == "Major" else 12)
        tonics[times >= segment["start_sec"]] = scale_tonic(key)
    return tonics

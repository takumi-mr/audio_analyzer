import os
from functools import partial

import numpy as np
import soundfile as sf

from analyzer.filter.IAudioFilter import IAudioFilter
from analyzer.parallel import run_parallel
from model.AudioSignal import AudioSignal

# シグナル辞書のキー接尾辞 -> 書き出すステム名
STEM_KEYS = {
    "vocal": "vocals",
    "drums": "drums",
    "bass": "bass",
    "guitar": "guitar",
    "piano": "piano",
    "other": "other",
}


def playback_stems(
    signals: dict[str, AudioSignal], target_key: str = "target"
) -> dict[str, AudioSignal]:
    """足し合わせると原曲になるステムを {書き出すステム名: シグナル} で返す。"""
    stems = {
        name: signals[f"{target_key}_{key}"]
        for key, name in STEM_KEYS.items()
        if f"{target_key}_{key}" in signals
    }
    # 6ステムの分離では other にギターとピアノも入っているため、重ならない残りを使う
    rest = signals.get(f"{target_key}_other_rest")
    if rest is not None:
        stems["other"] = rest
    return stems


def write_stems(stems: dict[str, np.ndarray], sample_rate: int, out_dir: str) -> None:
    """ステム群をFLACで保存する。クリップを避けつつ音量バランスを保つため全体を同率で縮小する"""
    os.makedirs(out_dir, exist_ok=True)
    peak = max(
        (float(np.max(np.abs(s), initial=0.0)) for s in stems.values()), default=0.0
    )
    scale = 0.99 / peak if peak > 0.99 else 1.0

    def write(name: str) -> None:
        path = os.path.join(out_dir, f"{name}.flac")
        sf.write(path, (stems[name] * scale).T, sample_rate)

    run_parallel(partial(write, name) for name in stems)


class StemExportFilter(IAudioFilter):
    """分離済みステムを再生・エフェクト用に保存する素通しフィルター"""

    def __init__(self, out_dir: str, target_key: str = "target"):
        self.out_dir = out_dir
        self.target_key = target_key
        self.stem_names: list[str] = []

    def apply(self, signals: dict[str, AudioSignal]) -> dict[str, AudioSignal]:
        found = playback_stems(signals, self.target_key)
        if found:
            sr = next(iter(found.values())).sample_rate
            write_stems({n: s.as_stereo() for n, s in found.items()}, sr, self.out_dir)
        self.stem_names = list(found)
        return signals

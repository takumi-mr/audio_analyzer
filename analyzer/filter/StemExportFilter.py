import os

import numpy as np
import soundfile as sf

from analyzer.filter.IAudioFilter import IAudioFilter
from model.AudioSignal import AudioSignal

# シグナル辞書のキー接尾辞 -> 書き出すステム名
STEM_KEYS = {"vocal": "vocals", "drums": "drums", "bass": "bass", "other": "other"}


def write_stems(stems: dict[str, np.ndarray], sample_rate: int, out_dir: str) -> None:
    """ステム群をFLACで保存する。クリップを避けつつ音量バランスを保つため全体を同率で縮小する"""
    os.makedirs(out_dir, exist_ok=True)
    peak = max(
        (float(np.max(np.abs(s), initial=0.0)) for s in stems.values()), default=0.0
    )
    scale = 0.99 / peak if peak > 0.99 else 1.0
    for name, stem in stems.items():
        sf.write(os.path.join(out_dir, f"{name}.flac"), (stem * scale).T, sample_rate)


class StemExportFilter(IAudioFilter):
    """分離済みステムを再生・エフェクト用に保存する素通しフィルター"""

    def __init__(self, out_dir: str, target_key: str = "target"):
        self.out_dir = out_dir
        self.target_key = target_key
        self.stem_names: list[str] = []

    def apply(self, signals: dict[str, AudioSignal]) -> dict[str, AudioSignal]:
        found = {
            name: signals[f"{self.target_key}_{key}"]
            for key, name in STEM_KEYS.items()
            if f"{self.target_key}_{key}" in signals
        }
        if found:
            sr = next(iter(found.values())).sample_rate
            write_stems({n: s.as_stereo() for n, s in found.items()}, sr, self.out_dir)
        self.stem_names = list(found)
        return signals

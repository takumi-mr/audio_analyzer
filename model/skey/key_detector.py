from functools import lru_cache
from pathlib import Path

import numpy as np
import torch

SAMPLE_RATE = 22050
MIN_SECONDS = 4.0  # 時間方向に128分の1へ縮めるため、これより短いと推論できない
WEIGHTS = Path(__file__).parent / "skey.safetensors"

# モデル出力の並び (原典の key_map)。表記は本リポジトリのシャープ系に揃えている
_MAJOR = ["A", "A#", "B", "C", "C#", "D", "D#", "E", "F", "F#", "G", "G#"]
_MINOR = ["B", "C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#"]
KEYS = [(k, "Major") for k in _MAJOR] + [(k, "Minor") for k in _MINOR]


@lru_cache(maxsize=1)
def _load(device: str):
    from safetensors.torch import load_file

    from model.skey.chromanet import ChromaNet
    from model.skey.hcqt import VQT

    weights = load_file(WEIGHTS)

    def part(name: str) -> dict[str, torch.Tensor]:
        return {
            k.removeprefix(f"{name}."): v
            for k, v in weights.items()
            if k.startswith(f"{name}.")
        }

    hcqt = VQT(harmonics=[1], fmin=27.5, n_bins=99)
    hcqt.load_state_dict(part("hcqt"))
    net = ChromaNet(
        n_bins=84,
        n_harmonics=1,
        out_channels=[2, 3, 40, 40, 30, 10, 3],
        kernels=[7, 7, 7, 7, 7, 5, 5],
        temperature=1,
    )
    net.load_state_dict(part("chromanet"))
    return hcqt.to(device).eval(), net.to(device).eval()


def key_probabilities(mono_22k: np.ndarray, device: str) -> np.ndarray:
    """22.05kHzモノラル波形から、KEYS の並びの24調の確率を返す"""
    if len(mono_22k) < MIN_SECONDS * SAMPLE_RATE:
        raise ValueError(f"S-KEYには{MIN_SECONDS:.0f}秒以上の音声が必要です。")
    peak = float(np.max(np.abs(mono_22k)))
    if peak <= 0:
        raise ValueError("無音のためキーを判定できません。")
    hcqt, net = _load(device)
    x = torch.from_numpy((mono_22k / peak).astype(np.float32)).to(device)
    with torch.inference_mode():
        return net(hcqt(x[None])[:, :, :84])[0].cpu().numpy()

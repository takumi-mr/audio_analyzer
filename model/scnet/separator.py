"""SCNet XL IHF による4ステムの音源分離。

重み: https://github.com/ZFTurbo/Music-Source-Separation-Training/releases/tag/v1.0.15
作者 (ZFTurbo) は重みを MIT ライセンスで公開している。学習には MUSDB18-HQ を使っている。
"""

import os
from collections.abc import Callable
from typing import Any

import librosa
import torch

from model.scnet.scnet import SCNet

WEIGHTS_URL = (
    "https://github.com/ZFTurbo/Music-Source-Separation-Training/releases/download/"
    "v1.0.15/model_scnet_ep_36_sdr_10.0891.ckpt"
)
WEIGHTS_SHA256 = "ac25975f0f5704f3d1a3c3c251505b7a0f417a22eafe82773440ee4f7e14b74f"
SOURCES = ("drums", "bass", "other", "vocals")
_CHUNK = 485100  # 学習時と同じ11秒
_BATCH = 2

# 配布元の config_musdb18_scnet_xl_more_wide_v5.yaml の値
_CONFIG: dict[str, Any] = {
    "sources": list(SOURCES),
    "audio_channels": 2,
    "dims": [4, 64, 128, 256],
    "nfft": 4096,
    "hop_size": 1024,
    "win_size": 4096,
    "normalized": True,
    "band_SR": [0.230, 0.370, 0.400],
    "band_stride": [1, 4, 4],
    "band_kernel": [3, 4, 4],
    "conv_depths": [3, 3, 3],
    "compress": 4,
    "conv_kernel": 3,
    "num_dplayer": 8,
    "expand": 1,
}


def _load_model(device: str) -> torch.nn.Module:
    folder = os.path.join(torch.hub.get_dir(), "checkpoints")
    path = os.path.join(folder, os.path.basename(WEIGHTS_URL))
    if not os.path.exists(path):
        os.makedirs(folder, exist_ok=True)
        torch.hub.download_url_to_file(WEIGHTS_URL, path, hash_prefix=WEIGHTS_SHA256)
    state = torch.load(path, map_location="cpu", weights_only=True)
    model = SCNet(**_CONFIG)
    model.load_state_dict(state.get("state", state.get("state_dict", state)))
    return model.to(device).eval()


class ScnetSeparator:
    """demucs.api.Separator と同じ呼び出し方で使える分離器"""

    samplerate = 44100

    def __init__(
        self, device: str, callback: Callable[[dict[str, Any]], None] | None = None
    ) -> None:
        self._device = device
        self._callback = callback
        self._model = _load_model(device)

    def separate_tensor(
        self, wav: torch.Tensor, sr: int
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """(2, サンプル数) の音声を分離し、(44.1kHz の入力, {ステム名: 音声}) を返す"""
        if sr != self.samplerate:
            wav = torch.from_numpy(
                librosa.resample(wav.numpy(), orig_sr=sr, target_sr=self.samplerate)
            )
        return wav, dict(zip(SOURCES, self._separate(wav), strict=True))

    @torch.no_grad()
    def _separate(self, wav: torch.Tensor) -> torch.Tensor:
        """窓を半分ずつ重ねて分離し、窓の中央ほど重くして平均する"""
        step = _CHUNK // 2
        length = wav.shape[1]
        # 曲の端も2つの窓で平均できるよう、前後に窓の半分を足す
        mode = "reflect" if length > step else "constant"
        padded = torch.nn.functional.pad(wav[None], (step, step), mode=mode)[0]
        total = padded.shape[1]
        ramp = torch.arange(1, step + 1, dtype=torch.float32) / step
        weight = torch.cat([ramp, ramp.flip(0)])

        mixed = torch.zeros(len(SOURCES), 2, total)
        weights = torch.zeros(total)
        starts = list(range(0, total - step, step))
        for i in range(0, len(starts), _BATCH):
            group = starts[i : i + _BATCH]
            chunks = [padded[:, s : s + _CHUNK] for s in group]
            batch = torch.stack(
                [torch.nn.functional.pad(c, (0, _CHUNK - c.shape[1])) for c in chunks]
            ).to(self._device)
            with torch.autocast(
                "cuda", dtype=torch.float16, enabled=self._device == "cuda"
            ):
                outputs = self._model(batch).float().cpu()
            for start, chunk, output in zip(group, chunks, outputs, strict=True):
                size = chunk.shape[1]
                mixed[..., start : start + size] += output[..., :size] * weight[:size]
                weights[start : start + size] += weight[:size]
            if self._callback is not None:
                self._callback(
                    {
                        "state": "end",
                        "segment_offset": group[-1],
                        "audio_length": total,
                        "model_idx_in_bag": 0,
                        "models": 1,
                    }
                )
        return (mixed / weights)[..., step : step + length]

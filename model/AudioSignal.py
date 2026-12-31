from dataclasses import dataclass

import numpy as np


@dataclass
class AudioSignal:
    data: np.ndarray  # 音声波形データ（1次元の浮動小数点配列）
    sample_rate: int  # サンプリング周波数 (Hz)
    duration_sec: float  # 音声の長さ (秒)
    # 再生・エフェクト用のステレオ波形 shape: (2, samples)。解析は常に data を使う
    stereo: np.ndarray | None = None

    def as_stereo(self) -> np.ndarray:
        """ステレオ波形を返す。モノラル音源の場合は左右に複製する"""
        if self.stereo is not None:
            return self.stereo
        return np.stack([self.data, self.data]).astype(np.float32)

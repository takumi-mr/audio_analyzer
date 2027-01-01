from functools import lru_cache
from typing import Any

import numpy as np
import torch

from analyzer.beat_grid import beats_per_bar, regularize_beats, tempo_from_beats
from analyzer.IAnalysisStrategy import IAnalysisStrategy
from model.AudioSignal import AudioSignal


@lru_cache(maxsize=1)
def _load_tracker(checkpoint: str, device: str):
    try:
        from beat_this.inference import Audio2Beats
    except ImportError as e:
        raise RuntimeError(
            "Beat This! が見つかりません。`pip install beat-this` を実行してください。"
        ) from e
    # dbn=True は非商用ライセンスの madmom が必要になるため使わない
    return Audio2Beats(checkpoint_path=checkpoint, device=device, dbn=False)


class BeatThisStrategy(IAnalysisStrategy):
    """
    学習済みモデル Beat This! で拍と小節頭を検出する戦略。

    beat_times / downbeat_times は後続の戦略にも共有されるため、他の戦略より先に実行する。
    """

    def __init__(
        self, checkpoint: str = "final0", fallback: IAnalysisStrategy | None = None
    ):
        """fallback: モデルを使えないときや、拍が見つからないときに代わりに使う戦略"""
        self.checkpoint = checkpoint
        self.fallback = fallback

    def analyze(
        self, signals: dict[str, AudioSignal], params: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        if self.fallback is None:
            return self._detect(signals)
        try:
            result = self._detect(signals)
            if result["status"] == "success":
                return result
            reason = result["message"]
        except Exception as e:
            reason = f"{type(e).__name__}: {e}"
        name = type(self.fallback).__name__
        print(f"[Warning: BeatThis] {reason} ({name} で代替します)")
        return self.fallback.analyze(signals, params)

    def _detect(self, signals: dict[str, AudioSignal]) -> dict[str, Any]:
        # 学習時と同じく、分離前のミックスを入力する
        signal = signals.get("target") or next(iter(signals.values()), None)
        if signal is None or len(signal.data) == 0:
            return {"status": "error", "message": "No audio signal available."}

        device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"[Strategy: BeatThis] 拍と小節頭を検出中 (デバイス: {device})...")
        beats, downbeats = _load_tracker(self.checkpoint, device)(
            np.asarray(signal.data, dtype=np.float32), signal.sample_rate
        )
        # 曲の途中で倍・半分の数え方に切り替わることがあるため、全体でそろえる
        beats, downbeats = regularize_beats(beats, downbeats)
        if len(beats) < 2:
            return {"status": "error", "message": "拍を検出できませんでした。"}

        result: dict[str, Any] = {
            "status": "success",
            "tempo_bpm": round(tempo_from_beats(beats), 1),
            "beat_times": [round(float(t), 3) for t in beats],
            "downbeat_times": [round(float(t), 3) for t in downbeats],
            "beat_engine": "beat_this",
        }
        meter = beats_per_bar(beats, downbeats)
        if meter:
            result["time_signature"] = f"{meter}/4"
        return result

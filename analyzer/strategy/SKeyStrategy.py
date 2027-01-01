from typing import Any

import librosa
import torch

from analyzer.IAnalysisStrategy import IAnalysisStrategy
from model.AudioSignal import AudioSignal


class SKeyStrategy(IAnalysisStrategy):
    """学習済みモデル S-KEY (Deezer) でキーを推定する戦略"""

    def analyze(
        self, signals: dict[str, AudioSignal], params: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        from model.skey.key_detector import KEYS, SAMPLE_RATE, key_probabilities

        signal = signals.get("target") or next(iter(signals.values()), None)
        if signal is None or len(signal.data) == 0:
            return {"status": "error", "message": "No audio signal available."}

        device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"[Strategy: S-KEY] 学習済みモデルでキーを推定中 (デバイス: {device})...")
        y = librosa.resample(
            signal.data, orig_sr=signal.sample_rate, target_sr=SAMPLE_RATE
        )
        try:
            probs = key_probabilities(y, device)
        except ValueError as e:
            return {"status": "error", "message": str(e)}

        best = int(probs.argmax())
        tonic, scale = KEYS[best]
        confidence = round(float(probs[best]), 3)
        return {
            "status": "success",
            "estimated_key": f"{tonic} {scale}",
            "key_tonic": tonic,
            "key_scale": scale,
            "confidence": confidence,
            "key_confidence": confidence,
            "key_engine": "skey",
        }

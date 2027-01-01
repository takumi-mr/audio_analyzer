import unittest

import numpy as np
import torch

from analyzer.btc_ensemble import (
    FRAME_SEC,
    SAMPLE_RATE,
    _combine_qualities,
    chord_probabilities,
    ensemble_inputs,
    pool_by_beat,
)
from model.AudioSignal import AudioSignal


def _tone(frequencies: list[float], seconds: float) -> np.ndarray:
    t = np.arange(int(SAMPLE_RATE * seconds)) / SAMPLE_RATE
    return np.concatenate([0.3 * np.sin(2 * np.pi * f * t) for f in frequencies])


def _signal(data: np.ndarray) -> AudioSignal:
    return AudioSignal(
        data=data, sample_rate=SAMPLE_RATE, duration_sec=len(data) / SAMPLE_RATE
    )


def _loudest_pitch_model(features: torch.Tensor) -> torch.Tensor:
    """最も強い音の音名を、そのメジャーコードとして答える疑似モデル。"""
    # CQT の最低音は C1、1半音あたり2ビン
    pitch = (features.argmax(dim=-1) / 2).round().long() % 12
    logits = torch.zeros(*features.shape[:2], 170, device=features.device)
    return logits.scatter(-1, (pitch * 14 + 1).unsqueeze(-1), 20.0)


class TestBtcEnsemble(unittest.TestCase):
    def setUp(self):
        self.device = torch.device("cpu")

    def _predict(self, inputs: list[AudioSignal]) -> np.ndarray:
        return chord_probabilities(_loudest_pitch_model, 0.0, 1.0, inputs, self.device)

    def test_shifted_predictions_return_to_original_pitch_and_time(self):
        """移調と窓ずらしの結果が、元の高さと時刻に戻ること"""
        probs = self._predict([_signal(_tone([261.63, 392.00], 12.0))])  # C4 → G4
        np.testing.assert_allclose(probs.sum(axis=1), 1.0, atol=1e-4)
        times = np.arange(len(probs)) * FRAME_SEC
        best = probs.argmax(axis=1)
        self.assertTrue(np.all(best[(times > 0.5) & (times < 11.7)] == 0 * 14 + 1))
        self.assertTrue(np.all(best[(times > 12.3) & (times < 23.5)] == 7 * 14 + 1))

    def test_inputs_of_different_length(self):
        """長さの違う入力でも、先頭の入力の長さで返すこと"""
        first = _signal(_tone([261.63], 11.0))
        probs = self._predict([first, _signal(_tone([261.63], 4.0))])
        self.assertEqual(len(probs), len(first.data) // 2048 + 1)
        self.assertTrue(np.all(np.isfinite(probs)))

    def test_very_short_audio(self):
        probs = self._predict([_signal(_tone([261.63], 0.5))])
        self.assertEqual(probs.argmax(axis=1)[len(probs) // 2], 1)

    def test_sevenths_follow_main_input(self):
        """ルートと三和音は平均に、7th の有無は解析対象の結果に従うこと"""
        averaged = np.full((1, 170), 1e-6)
        averaged[0, 1] = 0.9  # C
        main = np.full((1, 170), 1e-6)
        main[0, [14 * 7 + 1, 9]] = 0.7, 0.2  # G が有力で、C なら C7
        result = _combine_qualities(averaged, main)[0]
        self.assertEqual(result.argmax(), 9)
        self.assertAlmostEqual(result.sum(), averaged.sum(), places=5)

    def test_ensemble_inputs(self):
        target = _signal(_tone([261.63], 1.0))
        other = _signal(_tone([392.00], 1.0))
        self.assertEqual(len(ensemble_inputs({"target": target}, target)), 1)
        self.assertEqual(len(ensemble_inputs({"target_other": other}, other)), 1)
        both = ensemble_inputs({"target": target, "target_other": other}, other)
        self.assertIs(both[0], other)
        self.assertIs(both[1], target)

    def test_pool_by_beat(self):
        probs = np.zeros((40, 170), dtype=np.float32)
        probs[:20, 1] = 1.0
        probs[20:, 15] = 1.0
        beats = np.array([0.0, 20 * FRAME_SEC - 1e-6, 20 * FRAME_SEC])
        pooled = pool_by_beat(probs, beats, 3, 40 * FRAME_SEC)
        self.assertEqual(pooled.shape, (3, 170))
        self.assertEqual(pooled[0].argmax(), 1)
        # フレームを含まない短い拍は、最も近いフレームを使う
        self.assertEqual(pooled[1].argmax(), 15)
        self.assertEqual(pooled[2].argmax(), 15)


if __name__ == "__main__":
    unittest.main()

import unittest
from unittest.mock import patch

import librosa
import numpy as np

from analyzer.strategy.ChordEstimationStrategy import ChordEstimationStrategy
from model.AudioSignal import AudioSignal


class TestMIRPhase2(unittest.TestCase):
    def setUp(self):
        # 1秒分の C Major 和音 (C4=261.63Hz, E4=329.63Hz, G4=392.00Hz)
        self.sr = 22050
        self.duration = 1.0
        t = np.linspace(0, self.duration, int(self.sr * self.duration), endpoint=False)
        self.data = (
            0.3 * np.sin(2 * np.pi * 261.63 * t)
            + 0.3 * np.sin(2 * np.pi * 329.63 * t)
            + 0.3 * np.sin(2 * np.pi * 392.00 * t)
        )
        self.signal = AudioSignal(
            data=self.data, sample_rate=self.sr, duration_sec=self.duration
        )

    def test_chord_estimation_c_major(self):
        strategy = ChordEstimationStrategy()
        signals = {"target": self.signal}

        result = strategy.analyze(signals)

        self.assertEqual(result["status"], "success")
        self.assertIn("chords", result)
        self.assertGreater(len(result["chords"]), 0)

        # 最初のコード判定が "C" であることを期待
        first_span = result["chords"][0]
        self.assertEqual(first_span["chord"], "C")
        self.assertIn("start_sec", first_span)
        self.assertIn("end_sec", first_span)

        # タイムスパンの整合性
        self.assertEqual(first_span["start_sec"], 0.0)
        self.assertAlmostEqual(first_span["end_sec"], self.duration, delta=0.1)

    def test_chord_transition_keeps_self_probability(self):
        """同じコードにとどまる確率が、正規化で埋もれずに効いているか"""
        sr = 22050
        t = np.arange(sr * 8) / sr
        y = np.sum([np.sin(2 * np.pi * f * t) for f in (261.63, 329.63, 392.0)], axis=0)
        signals = {"target": AudioSignal(0.1 * y, sr, 8.0)}
        params = {"beat_times": np.arange(0, 8, 0.5).tolist()}
        with patch("librosa.sequence.viterbi", wraps=librosa.sequence.viterbi) as spy:
            ChordEstimationStrategy("heuristic").analyze(signals, params)
        transition = spy.call_args.args[1]
        np.testing.assert_allclose(np.diag(transition), 0.96)
        np.testing.assert_allclose(transition.sum(axis=1), 1.0)


if __name__ == "__main__":
    unittest.main()

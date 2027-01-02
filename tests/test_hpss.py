import unittest

import librosa
import numpy as np

from analyzer.filter.HermonicSeparationFilter import HarmonicSeparationFilter
from analyzer.hpss import harmonic_audio, hpss, percussive_audio
from model.AudioSignal import AudioSignal


class TestHpss(unittest.TestCase):
    def test_matches_librosa_at_any_length(self):
        """断片の境目や、最後の断片が極端に短いときも librosa と一致する"""
        rng = np.random.default_rng(0)
        for count in (1, 20, 512, 513, 520, 1100):
            spec = rng.random((129, count), dtype=np.float32)
            with self.subTest(count=count):
                expected = librosa.decompose.hpss(spec, margin=1.2)
                for a, b in zip(hpss(spec, 1.2), expected, strict=True):
                    np.testing.assert_array_equal(a, b)

    def test_audio_matches_librosa(self):
        y = np.random.default_rng(1).standard_normal(22050 * 15).astype(np.float32)
        harmonic, percussive = librosa.effects.hpss(y, margin=1.5)
        np.testing.assert_array_equal(harmonic_audio(y, 1.5), harmonic)
        np.testing.assert_array_equal(percussive_audio(y, 1.5), percussive)

    def test_harmonic_filter_runs_only_when_needed(self):
        signal = AudioSignal(np.zeros(4096, dtype=np.float32), 22050, 4096 / 22050)
        keys = ("target", "target_other", "target_vocal")
        separated = HarmonicSeparationFilter().apply(dict.fromkeys(keys, signal))
        self.assertNotIn("target_harmonic", separated)
        # 簡易分割ではボーカルがなく、サビ検出が調波成分を使う
        fast = HarmonicSeparationFilter().apply(dict.fromkeys(keys[:2], signal))
        self.assertIn("target_harmonic", fast)


if __name__ == "__main__":
    unittest.main()

import unittest

import numpy as np

from analyzer.filter.FastStemFilter import FastStemFilter
from effect.dsp import (
    FxContext,
    eq,
    limiter_gain,
    lp,
    modulated_delay,
    rms,
    time_stretch,
)
from effect.GenreTransformer import GenreTransformer
from effect.presets import PRESETS
from effect.synth import parse_chord
from model.AudioSignal import AudioSignal

SR = 22050


def make_stems(seconds: float = 8.0, bpm: float = 120.0) -> dict[str, np.ndarray]:
    t = np.arange(int(SR * seconds)) / SR
    pulse = np.exp(-(t % (60 / bpm)) / 0.03)
    drums = 0.4 * pulse * np.sin(2 * np.pi * 70 * t)
    bass = 0.2 * np.sin(2 * np.pi * 65.4 * t)
    other = 0.1 * sum(np.sin(2 * np.pi * f * t) for f in (261.6, 329.6, 392.0))
    stems = {"drums": drums, "bass": bass, "other": other, "vocals": 0.3 * other}
    return {k: np.stack([v, v]).astype(np.float32) for k, v in stems.items()}


def mixdown(stems: dict[str, np.ndarray]) -> np.ndarray:
    return np.sum(list(stems.values()), axis=0)


CHORDS = [
    {"chord": "C", "start_sec": 0.0, "end_sec": 4.0},
    {"chord": "Am7/G", "start_sec": 4.0, "end_sec": 7.0},
    {"chord": "N", "start_sec": 7.0, "end_sec": 8.0},
]


class TestDsp(unittest.TestCase):
    def test_time_stretch_keeps_pitch_and_level(self):
        t = np.arange(SR * 6) / SR
        x = np.stack([np.sin(2 * np.pi * 440 * t)] * 2).astype(np.float32)
        for rate in (0.8621, 0.909, 1.1):  # 0.909 は librosa 1.1 が例外を出す比率
            y = time_stretch(x, rate, 2048)
            self.assertEqual(y.shape[1], round(x.shape[1] / rate))
            middle = y[0, SR : SR * 4]
            spectrum = np.abs(np.fft.rfft(middle * np.hanning(len(middle))))
            self.assertAlmostEqual(np.argmax(spectrum) / 3, 440, delta=1)
            self.assertAlmostEqual(rms(middle), rms(x), delta=0.02)

    def test_modulated_delay_matches_interpolation(self):
        """区間に分けて計算しても、全体を一度に補間した結果と一致すること"""
        x = np.random.default_rng(0).standard_normal((2, 100_000)).astype(np.float32)
        out = modulated_delay(x, SR, 12.0, 3.0, 0.6, np.pi / 2)
        t = np.arange(x.shape[1])
        for ch in range(2):
            lfo = np.sin(2 * np.pi * 0.6 * t / SR + ch * np.pi / 2)
            expected = np.interp(t - (12.0 + 3.0 * lfo) * SR / 1000, t, x[ch])
            np.testing.assert_allclose(out[ch], expected, atol=1e-6)

    def test_limiter_guarantees_ceiling(self):
        noise = np.random.default_rng(0).standard_normal((2, SR)) * 2
        limited = noise * limiter_gain(noise, SR, 0.9)
        self.assertLessEqual(np.max(np.abs(limited)), 0.9 + 1e-6)

    def test_lowpass_removes_high_frequency(self):
        t = np.arange(SR) / SR
        x = np.stack([np.sin(2 * np.pi * 5000 * t)] * 2).astype(np.float32)
        y = eq(lp(500))(x, FxContext(SR, 0.5))
        self.assertLess(rms(y[:, SR // 4 : -SR // 4]), 0.001)


class TestChordParsing(unittest.TestCase):
    def test_parse(self):
        self.assertEqual(parse_chord("C"), (0, 0, (0, 4, 7)))
        self.assertEqual(parse_chord("C#m7/E"), (1, 4, (0, 3, 7, 10)))
        self.assertEqual(parse_chord("Gm9"), (7, 7, (0, 3, 7)))
        for name in ("N", "X", ""):
            self.assertIsNone(parse_chord(name))


class TestGenreTransformer(unittest.TestCase):
    def test_all_presets_render_safely(self):
        stems = make_stems()
        source = rms(mixdown(stems))
        for genre, preset in PRESETS.items():
            with self.subTest(genre=genre):
                result = GenreTransformer().transform(
                    stems, SR, genre, CHORDS, [{"start_sec": 4.0}], 120.0
                )
                mix = mixdown(result.stems)
                self.assertTrue(np.isfinite(mix).all())
                self.assertLessEqual(np.max(np.abs(mix)), 0.96)
                self.assertGreater(rms(mix), source * 0.7)
                self.assertAlmostEqual(
                    mix.shape[1] / (SR * 8.0), result.time_ratio, delta=0.01
                )
                self.assertEqual("synth" in result.stems, preset.chords is not None)
                self.assertEqual(len({s.shape for s in result.stems.values()}), 1)

    def test_zero_intensity_keeps_original(self):
        stems = make_stems()
        result = GenreTransformer().transform(stems, SR, "lofi", CHORDS, intensity=0.0)
        self.assertEqual(result.time_ratio, 1.0)
        np.testing.assert_allclose(mixdown(result.stems), mixdown(stems), atol=0.01)

    def test_guitar_and_piano_are_processed_as_accompaniment(self):
        """ギターとピアノが原音のまま残らず、other と同じ加工を受けること"""
        stems = make_stems()
        six = {**stems, "guitar": stems["other"], "piano": stems["other"]}
        for genre in ("rock", "ambient"):
            out = GenreTransformer().transform(six, SR, genre, [], tempo_bpm=120.0)
            np.testing.assert_allclose(out.stems["guitar"], out.stems["piano"])
            np.testing.assert_allclose(
                out.stems["guitar"], out.stems["other"], atol=1e-5
            )

    def test_silence_and_missing_chords(self):
        silent = {"other": np.zeros((2, SR * 5), dtype=np.float32)}
        result = GenreTransformer().transform(silent, SR, "rock")
        self.assertTrue(np.isfinite(result.stems["other"]).all())

    def test_invalid_arguments(self):
        with self.assertRaises(ValueError):
            GenreTransformer().transform(make_stems(), SR, "polka")
        with self.assertRaises(ValueError):
            GenreTransformer().transform(make_stems(), SR, "rock", intensity=1.5)


class TestFastStemFilter(unittest.TestCase):
    def test_stems_sum_to_mix(self):
        mix = mixdown(make_stems(3.0))
        signal = AudioSignal(mix.mean(axis=0), SR, 3.0, stereo=mix)
        result = FastStemFilter().apply({"target": signal})
        total = sum(
            result[f"target_{k}"].as_stereo() for k in ("drums", "bass", "other")
        )
        np.testing.assert_allclose(total, mix, atol=1e-4)


if __name__ == "__main__":
    unittest.main()

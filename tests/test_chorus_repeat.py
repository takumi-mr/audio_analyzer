import unittest

import numpy as np

from analyzer.key_segments import tonics_at
from analyzer.strategy.ChorusDetectionRepeatStrategy import (
    ChorusDetectionRepeatStrategy,
)
from model.AudioSignal import AudioSignal

SR = 22050
BEAT = 0.5
VERSE = [(220.0, 261.63, 329.63), (174.61, 220.0, 261.63)]  # Am F
CHORUS = [(261.63, 329.63, 392.0), (196.0, 246.94, 293.66)]  # C G


def section(chords, bars: int, loud: bool) -> np.ndarray:
    """1小節ごとに和音が変わる区間。サビ (loud) は大きく、打楽器が入る"""
    rng = np.random.default_rng(0)
    t = np.arange(int(4 * BEAT * SR)) / SR
    parts = []
    for bar in range(bars):
        tone = np.sum(
            [np.sin(2 * np.pi * f * t) for f in chords[bar % 2]],
            axis=0,
        )
        y = (0.2 if loud else 0.05) * tone
        if loud:
            y += 0.2 * rng.standard_normal(len(t)) * np.exp(-20 * (t % BEAT))
        parts.append(y)
    return np.concatenate(parts)


class TestChorusRepeat(unittest.TestCase):
    def setUp(self):
        # Aメロ16秒 → サビ16秒 を3回繰り返す
        verse, chorus = section(VERSE, 8, False), section(CHORUS, 8, True)
        data = np.concatenate([verse, chorus] * 3)
        duration = len(data) / SR
        self.signals = {"target": AudioSignal(data, SR, duration)}
        beats = np.arange(0, duration, BEAT)
        self.params = {
            "beat_times": beats.tolist(),
            "downbeat_times": beats[::4].tolist(),
        }

    def test_finds_every_chorus_and_skips_verses(self):
        result = ChorusDetectionRepeatStrategy().analyze(self.signals, self.params)
        self.assertEqual(result["chorus_method_repeat"], "repeated_sections")
        time = np.arange(0, 96, 0.1)
        found = np.zeros(len(time), dtype=bool)
        for s in result["chorus_sections_repeat"]:
            found |= (time >= s["start_sec"]) & (time < s["end_sec"])
        expected = time % 32 >= 16
        self.assertGreater(np.mean(found == expected), 0.85)

    def test_adds_transposed_chorus_only_from_another_key(self):
        """高さをそろえると組に似ている区間を、別の調にあるときだけ加えるか"""
        rng = np.random.default_rng(0)
        beats, length = 320, 32
        features = rng.standard_normal((12, beats))
        chorus = features[:, 64:96]
        for start in (160, 256):  # 64拍目からのサビを2か所で繰り返す
            features[:, start : start + length] = chorus
        features /= np.linalg.norm(features, axis=0)
        aligned = features.T @ features
        bars = np.arange(0, beats, 4)

        def added(change: int) -> list[int]:
            tonics = np.where(np.arange(beats) < change, 10, 0)
            return ChorusDetectionRepeatStrategy()._transposed_repeats(
                aligned, tonics, bars, [160, 256], length
            )

        self.assertEqual(added(128), [64])
        self.assertEqual(added(0), [])

    def test_modulation_does_not_break_detection(self):
        """転調の区間が共有されても、もとのサビを失わないか"""
        base = ChorusDetectionRepeatStrategy().analyze(self.signals, self.params)
        segments = [
            {"start_sec": 0.0, "end_sec": 32.0, "key": "A Minor"},
            {"start_sec": 32.0, "end_sec": 96.0, "key": "D Major"},
        ]
        result = ChorusDetectionRepeatStrategy().analyze(
            self.signals, self.params | {"key_segments": segments}
        )
        for section_ in base["chorus_sections_repeat"]:
            self.assertIn(section_, result["chorus_sections_repeat"])

    def test_tonics_follow_key_segments(self):
        times = np.array([0.0, 31.0, 32.0, 90.0])
        segments = [
            {"start_sec": 0.0, "end_sec": 32.0, "key": "A Minor"},
            {"start_sec": 32.0, "end_sec": 96.0, "key": "D Major"},
        ]
        tonics = tonics_at({"key_segments": segments}, times)
        assert tonics is not None
        self.assertEqual(tonics.tolist(), [0, 0, 2, 2])
        self.assertIsNone(tonics_at({"key_segments": segments[:1]}, times))
        self.assertIsNone(tonics_at(None, times))

    def test_falls_back_without_downbeats_or_for_short_songs(self):
        beats_only = {"beat_times": self.params["beat_times"]}
        short = {"target": AudioSignal(self.signals["target"].data[: SR * 10], SR, 10)}
        for signals, params in (
            (self.signals, beats_only),
            (self.signals, None),
            (short, self.params),
        ):
            result = ChorusDetectionRepeatStrategy().analyze(signals, params)
            self.assertEqual(result["status"], "success")
            self.assertEqual(result["chorus_method_repeat"], "beat_ssm_fallback")
            self.assertGreater(len(result["chorus_sections_repeat"]), 0)

    def test_silence_and_empty(self):
        silent = {"target": AudioSignal(np.zeros(SR * 60), SR, 60.0)}
        result = ChorusDetectionRepeatStrategy().analyze(silent, self.params)
        self.assertEqual(result["status"], "success")
        empty = {"target": AudioSignal(np.zeros(0), SR, 0.0)}
        result = ChorusDetectionRepeatStrategy().analyze(empty, self.params)
        self.assertEqual(result["status"], "error")


if __name__ == "__main__":
    unittest.main()

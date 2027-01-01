import unittest

import numpy as np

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
        tone = np.sum([np.sin(2 * np.pi * f * t) for f in chords[bar % 2]], axis=0)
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

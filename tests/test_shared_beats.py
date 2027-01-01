import contextlib
import io
import unittest
from unittest.mock import patch

import numpy as np

from analyzer.beat_grid import beats_per_bar, shared_beats, tempo_from_beats
from analyzer.strategy.BeatThisStrategy import BeatThisStrategy
from analyzer.strategy.ChordEstimationStrategy import ChordEstimationStrategy
from analyzer.strategy.ChorusDetectionBeatSSMStrategy import (
    ChorusDetectionBeatSSMStrategy,
)
from analyzer.strategy.SKeyStrategy import SKeyStrategy
from analyzer.strategy.SlidingWindowBeatStrategy import SlidingWindowBeatStrategy
from effect.GenreTransformer import GenreTransformer
from model.AudioSignal import AudioSignal

SR = 22050


def progression(chords: list[tuple[int, int, int]], seconds: float) -> AudioSignal:
    t = np.arange(int(SR * seconds)) / SR
    parts = [
        sum(0.1 * np.sin(2 * np.pi * 440 * 2 ** ((m - 69) / 12) * t) for m in chord)
        for chord in chords
    ]
    data = np.concatenate(parts).astype(np.float32)
    return AudioSignal(data, SR, len(data) / SR)


C, F, G = (60, 64, 67), (60, 65, 69), (59, 62, 67)


class TestBeatGrid(unittest.TestCase):
    def test_tempo_averages_out_frame_rounding(self):
        beats = np.round(np.arange(64) * 60 / 116 / 0.02) * 0.02
        self.assertAlmostEqual(tempo_from_beats(beats), 116, delta=0.5)

    def test_meter_and_short_grids(self):
        beats = np.arange(24) * 0.5
        self.assertEqual(beats_per_bar(beats, beats[::3]), 3)
        self.assertEqual(beats_per_bar(beats, beats[1::4]), 4)
        self.assertIsNone(beats_per_bar(beats, beats[:1]))
        self.assertIsNone(shared_beats(None))
        self.assertIsNone(shared_beats({"beat_times": [0.0, 0.5]}))


class TestSharedBeats(unittest.TestCase):
    def setUp(self):
        self.signal = progression([C, F, G, C], 4.0)
        self.beats = [round(0.1 + 0.5 * i, 3) for i in range(31)]
        self.params = {"beat_times": self.beats, "downbeat_times": self.beats[::4]}

    def test_beat_this_output(self):
        def tracker(_signal, _sr):
            return np.array(self.beats), np.array(self.beats[::4])

        with patch(
            "analyzer.strategy.BeatThisStrategy._load_tracker", return_value=tracker
        ):
            result = BeatThisStrategy().analyze({"target": self.signal})
        self.assertEqual(result["tempo_bpm"], 120.0)
        self.assertEqual(result["time_signature"], "4/4")
        self.assertEqual(result["downbeat_times"], self.beats[::4])

    def test_strategies_do_not_track_beats_again(self):
        strategies = [
            ChordEstimationStrategy("heuristic"),
            ChorusDetectionBeatSSMStrategy(),
            SlidingWindowBeatStrategy(),
        ]
        log = io.StringIO()
        with (
            patch("librosa.beat.beat_track", side_effect=AssertionError("再検出")),
            contextlib.redirect_stdout(log),
        ):
            for strategy in strategies:
                result = strategy.analyze({"target": self.signal}, self.params)
                self.assertEqual(result["status"], "success", type(strategy).__name__)
        # 内部エラーで代替処理へ切り替わっても status は success になるため、警告も見る
        self.assertNotIn("[Warning]", log.getvalue())

    def test_chorus_boundaries_snap_to_detected_downbeats(self):
        beat_times = np.array(self.beats)
        snapped = ChorusDetectionBeatSSMStrategy()._snap_to_section_boundaries(
            [{"start_sec": 5.4, "end_sec": 12.0}],
            beat_times,
            np.ones((12, len(beat_times))),
            downbeats=beat_times[2::4],  # 1.1, 3.1, 5.1, ...
        )
        self.assertAlmostEqual(snapped[0]["start_sec"], 5.1)

    def test_remix_uses_detected_downbeats(self):
        beats = np.arange(16) * 0.5
        chords = [{"start_sec": float(t), "chord": "C"} for t in beats[::4]]
        aligned = GenreTransformer._align_to_bar(
            beats, {}, SR, chords, downbeat_times=[float(t) for t in beats[1::4]]
        )
        # 1拍目が小節頭 → 前に3拍足され、足した拍から数えて4拍目が beats[1]
        self.assertEqual(len(aligned), len(beats) + 3)
        self.assertAlmostEqual(aligned[4], beats[1])


class TestSKey(unittest.TestCase):
    def test_detects_key_with_bundled_weights(self):
        result = SKeyStrategy().analyze({"target": progression([C, F, G, C] * 2, 2.0)})
        self.assertEqual(result["estimated_key"], "C Major")
        self.assertEqual(result["key_engine"], "skey")

    def test_rejects_short_or_silent_audio(self):
        silent = AudioSignal(np.zeros(SR * 8, dtype=np.float32), SR, 8.0)
        for signal in (progression([C], 1.0), silent):
            self.assertEqual(
                SKeyStrategy().analyze({"target": signal})["status"], "error"
            )


if __name__ == "__main__":
    unittest.main()

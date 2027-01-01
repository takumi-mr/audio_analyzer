import contextlib
import io
import unittest
from unittest.mock import Mock, patch

import numpy as np

from analyzer.beat_grid import (
    beats_per_bar,
    regularize_beats,
    shared_beats,
    tempo_from_beats,
)
from analyzer.strategy.BeatThisStrategy import BeatThisStrategy
from analyzer.strategy.ChordEstimationStrategy import ChordEstimationStrategy
from analyzer.strategy.ChorusDetectionBeatSSMStrategy import (
    ChorusDetectionBeatSSMStrategy,
)
from analyzer.strategy.SimpleBeatStrategy import SimpleBeatStrategy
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


class TestRegularizeBeats(unittest.TestCase):
    """検出器と同じ20ms刻みの拍で確かめる"""

    def setUp(self):
        self.beats = np.round(np.arange(128) * 60 / 135 / 0.02) * 0.02

    def check(self, beats, downbeats, expected_beats, expected_downbeats):
        fixed, bars = regularize_beats(beats, downbeats)
        self.assertEqual(len(fixed), len(expected_beats))
        np.testing.assert_allclose(fixed, expected_beats, atol=0.021)
        self.assertEqual(len(bars), len(expected_downbeats))
        np.testing.assert_allclose(bars, expected_downbeats, atol=0.021)

    def test_clean_grids_are_unchanged(self):
        for meter in (3, 4, 7):
            bars = self.beats[1::meter]
            self.check(self.beats, bars, self.beats, bars)

    def test_half_time_section_is_filled(self):
        b = self.beats
        beats = np.concatenate([b[:48], b[48:80:2], b[80:]])
        bars = np.concatenate([b[:48:4], b[48:80:8], b[80::4]])
        self.check(beats, bars, b, b[::4])

    def test_double_time_section_is_thinned(self):
        b = self.beats
        middle = (b[48:80] + b[49:81]) / 2
        beats = np.sort(np.concatenate([b, middle]))
        bars = np.sort(np.concatenate([b[::4], b[50:80:4]]))
        self.check(beats, bars, b, b[::4])

    def test_duplicates_and_dropouts(self):
        b = self.beats
        beats = np.sort(np.append(np.delete(b, [21, 62, 63]), [b[40] + 0.08]))
        bars = np.sort(np.append(b[::4], b[40] + 0.08))
        self.check(beats, bars, b, b[::4])

    def test_real_changes_are_kept(self):
        # テンポチェンジ (倍・半分以外)、2/4の挿入、長い休止は誤検出ではない
        for bpm in (100, 160, 180):
            tail = self.beats[-1] + np.arange(1, 65) * 60 / bpm
            beats = np.concatenate([self.beats, tail])
            self.check(beats, beats[::4], beats, beats[::4])
        bars = np.concatenate([self.beats[:64:4], self.beats[66::4]])
        bars = np.insert(bars, 16, self.beats[64])
        self.check(self.beats, bars, self.beats, bars)
        rest = np.concatenate([self.beats[:64], self.beats[64:] + 8.0])
        self.check(rest, rest[::4], rest, rest[::4])

    def test_short_or_empty_input(self):
        for n in (0, 1, 5):
            fixed, bars = regularize_beats(self.beats[:n], np.array([]))
            self.assertEqual((len(fixed), len(bars)), (n, 0))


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

    def test_falls_back_when_model_is_unavailable_or_finds_nothing(self):
        def no_beats(_signal, _sr):
            return np.array([]), np.array([])

        target = "analyzer.strategy.BeatThisStrategy._load_tracker"
        signals = {"target": self.signal}
        for load in (Mock(side_effect=OSError("offline")), Mock(return_value=no_beats)):
            with patch(target, load):
                result = BeatThisStrategy(fallback=SimpleBeatStrategy()).analyze(
                    signals
                )
            self.assertEqual(result["status"], "success")
            self.assertEqual(result["beat_engine"], "librosa")
            self.assertNotIn("beat_times", result)

        # 比較評価では代替せず、失敗として扱う
        with patch(target, side_effect=OSError("offline")), self.assertRaises(OSError):
            BeatThisStrategy().analyze(signals)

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

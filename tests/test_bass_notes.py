import unittest
from collections.abc import Sequence

import librosa
import numpy as np

from analyzer.bass_notes import beat_bass_notes
from analyzer.strategy.BTCChordEstimationStrategy import BTCChordEstimationStrategy
from analyzer.strategy.ChordEstimationStrategy import (
    ChordEstimationStrategy,
    replace_passing_chords,
)
from model.AudioSignal import AudioSignal

SR = 22050


def bass_line(notes: Sequence[int | None], beat_sec: float, detune: float = 0.0):
    """拍ごとに1音ずつ鳴らしたベース (None は休符) と、拍の時刻"""
    n = int(beat_sec * SR)
    t = np.arange(n) / SR
    edge = np.minimum(1, t / 0.005) * np.minimum(1, t[::-1] / 0.01)
    parts = []
    for note in notes:
        if note is None:
            parts.append(np.zeros(n))
            continue
        f0 = float(librosa.midi_to_hz(note + detune))
        tone = np.sum([np.sin(2 * np.pi * f0 * k * t) / k for k in range(1, 5)], axis=0)
        parts.append(0.3 * tone * np.exp(-2 * t) * edge)
    return np.concatenate(parts), np.arange(len(notes)) * n / SR


def estimate(notes: Sequence[int | None], beat_sec: float, detune: float = 0.0):
    y, beats = bass_line(notes, beat_sec, detune)
    return beat_bass_notes(y, SR, beats, len(y) / SR)


class TestBeatBassNotes(unittest.TestCase):
    def test_fast_line_is_not_blurred(self):
        """175 BPM で毎拍動いても、前後の音と混ざらない"""
        notes = [38, 33, 45, 29, 40, 31, 43, 36, 28, 41, 34, 46] * 3
        self.assertEqual(estimate(notes, 60 / 175), [n % 12 for n in notes])

    def test_rest_has_no_note(self):
        notes = [36, None, None, 43] * 4
        result = estimate(notes, 0.5)
        self.assertEqual(result, [0, None, None, 7] * 4)

    def test_detuned_recording(self):
        """基準ピッチが半音近くの境目までずれていても、音の並びは変わらない"""
        notes = [36, 38, 40, 41, 43, 45] * 3
        self.assertEqual(estimate(notes, 0.5, 0.4), [n % 12 for n in notes])

    def test_silence_and_empty(self):
        beats = np.array([0.0, 0.5])
        self.assertEqual(beat_bass_notes(np.zeros(SR), SR, beats, 1.0), [None, None])
        self.assertEqual(beat_bass_notes(np.zeros(0), SR, beats, 1.0), [None, None])


class TestPassingChords(unittest.TestCase):
    """実際の曲で確かめた、残すべきコードと戻すべきコードの例"""

    TONES = {
        "Cm": (0, 3, 7),
        "D#": (3, 7, 10),
        "G": (7, 11, 2),
        "D": (2, 6, 9),
        "A": (9, 1, 4),
        "Bm": (11, 2, 6),
    }

    def replaced(self, chords, light, downbeat):
        """3拍のうち中央の拍が、どのコードになるか"""
        names = list(self.TONES)
        tones = np.array([[p in self.TONES[n] for p in range(12)] for n in names])
        path = np.array([names.index(c) for c in chords])
        light_path = np.array([path[0], names.index(light), path[2]])
        result = replace_passing_chords(
            path, light_path, np.array([False, downbeat, False]), tones
        )
        return names[result[1]]

    def test_passing_bass_returns_to_previous_chord(self):
        self.assertEqual(self.replaced(["Cm", "D#", "G"], "Cm", False), "Cm")

    def test_change_on_downbeat_is_kept(self):
        self.assertEqual(self.replaced(["Cm", "D#", "G"], "Cm", True), "D#")

    def test_real_chord_with_few_common_tones_is_kept(self):
        self.assertEqual(self.replaced(["D", "A", "Bm"], "D", False), "A")

    def test_longer_change_is_kept(self):
        self.assertEqual(self.replaced(["Cm", "D#", "D#"], "Cm", False), "D#")

    def test_unrelated_light_chord_is_ignored(self):
        self.assertEqual(self.replaced(["Cm", "D#", "G"], "Bm", False), "D#")


class TestSlashChords(unittest.TestCase):
    """Cの和音の下で、ベースが C → 休符 → E と動く曲"""

    def setUp(self):
        bass, beats = bass_line([36] * 8 + [None] * 8 + [40] * 8, 0.5)
        t = np.arange(len(bass)) / SR
        chord = np.sum(
            [0.2 * np.sin(2 * np.pi * f * t) for f in (261.63, 329.63, 392.0)], axis=0
        )
        drums = librosa.clicks(times=beats, sr=SR, length=len(bass))
        self.signals = {
            name: AudioSignal(data, SR, len(bass) / SR)
            for name, data in (
                ("target", chord + bass + drums),
                ("target_other", chord),
                ("target_bass", bass),
                ("target_drums", drums),
            )
        }
        self.params = {"beat_times": beats.tolist()}

    def check(self, strategy):
        for params in (self.params, None):  # 拍を共有した場合と、しない場合
            chords = strategy.analyze(self.signals, params)["chords"]

            def at(sec, chords=chords):
                return next(c for c in chords if c["start_sec"] <= sec < c["end_sec"])

            self.assertFalse(at(2.2)["is_slash"])
            self.assertFalse(at(6.2)["is_slash"])
            self.assertEqual((at(10.2)["chord"], at(10.2)["bass"]), ("C/E", "E"))

    def test_btc(self):
        self.check(BTCChordEstimationStrategy())

    def test_hybrid_with_weak_bass_weight(self):
        self.check(ChordEstimationStrategy("hybrid", bass_weight=0.3))

    def test_ignore_passing_bass_with_and_without_downbeats(self):
        """Cの和音の途中でベースが1拍だけEに動いても、コードはCのまま"""
        bass, beats = bass_line(([36, 36, 40, 36]) * 6, 0.5)
        self.signals["target_bass"] = AudioSignal(bass, SR, len(bass) / SR)
        strategy = ChordEstimationStrategy("hybrid", ignore_passing_bass=True)
        downbeats = {"downbeat_times": beats[::4].tolist()}
        for extra in (downbeats, {}):  # 小節頭がなくてもエラーにしない
            params = {"beat_times": beats.tolist(), **extra}
            chords = strategy.analyze(self.signals, params)["chords"]
            self.assertGreater(len(chords), 0)
            if extra:
                self.assertEqual({c["root"] for c in chords}, {"C"})


if __name__ == "__main__":
    unittest.main()

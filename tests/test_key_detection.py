import unittest

import numpy as np

from analyzer.key_segments import track_keys
from analyzer.strategy.KeyDetectionStrategy import KeyDetectionStrategy
from model.AudioSignal import AudioSignal


class TestKeyDetectionTwoTier(unittest.TestCase):
    def setUp(self):
        self.sr = 22050
        self.duration = 2.0
        self.t = np.linspace(
            0, self.duration, int(self.sr * self.duration), endpoint=False
        )

    def _synth_tone(self, freq: float) -> np.ndarray:
        return 0.3 * np.sin(2 * np.pi * freq * self.t)

    def test_c_major_with_bass(self):
        """C Major の和声（C4, E4, G4）と C2 ベース音から C Major が正しく検出されるか"""
        treble_data = (
            self._synth_tone(261.63)
            + self._synth_tone(329.63)
            + self._synth_tone(392.00)
        )
        bass_data = self._synth_tone(65.41)

        signals = {
            "target_other": AudioSignal(treble_data, self.sr, self.duration),
            "target_bass": AudioSignal(bass_data, self.sr, self.duration),
        }

        strategy = KeyDetectionStrategy()
        result = strategy.analyze(signals)

        self.assertEqual(result["status"], "success")
        self.assertEqual(result["key_tonic"], "C")
        self.assertEqual(result["key_scale"], "Major")

    def test_a_minor_with_bass(self):
        """A Minor の和声（A3, C4, E4）と A1 ベース音から A Minor が正しく検出されるか"""
        treble_data = (
            self._synth_tone(220.00)
            + self._synth_tone(261.63)
            + self._synth_tone(329.63)
        )
        bass_data = self._synth_tone(55.00)

        signals = {
            "target_other": AudioSignal(treble_data, self.sr, self.duration),
            "target_bass": AudioSignal(bass_data, self.sr, self.duration),
        }

        strategy = KeyDetectionStrategy()
        result = strategy.analyze(signals)

        self.assertEqual(result["status"], "success")
        self.assertEqual(result["key_tonic"], "A")
        self.assertEqual(result["key_scale"], "Minor")

    def test_key_detection_with_chord_progression_c_major(self):
        """コード進行 (F -> G -> Em -> Am, G -> C) と連携して C Major が強固に判定されるか"""
        # 微弱なノイズ波形
        data = self._synth_tone(261.63)
        signals = {"target": AudioSignal(data, self.sr, self.duration)}

        # ポップス定番進行 (王道進行 + ドミナント終止)
        params = {
            "chords": [
                {"chord": "F", "start_sec": 0.0, "end_sec": 1.0},
                {"chord": "G", "start_sec": 1.0, "end_sec": 2.0},
                {"chord": "Em", "start_sec": 2.0, "end_sec": 3.0},
                {"chord": "Am", "start_sec": 3.0, "end_sec": 4.0},
                {"chord": "G7", "start_sec": 4.0, "end_sec": 5.0},
                {"chord": "C", "start_sec": 5.0, "end_sec": 6.0},
            ]
        }

        strategy = KeyDetectionStrategy()
        result = strategy.analyze(signals, params)

        self.assertEqual(result["status"], "success")
        self.assertEqual(result["key_tonic"], "C")
        self.assertEqual(result["key_scale"], "Major")

    def test_key_detection_with_chord_progression_a_minor(self):
        """コード進行 (Am -> Dm -> E7 -> Am) と連携して A Minor が強固に判定されるか"""
        data = self._synth_tone(220.00)
        signals = {"target": AudioSignal(data, self.sr, self.duration)}

        params = {
            "chords": [
                {"chord": "Am", "start_sec": 0.0, "end_sec": 2.0},
                {"chord": "Dm", "start_sec": 2.0, "end_sec": 4.0},
                {"chord": "E7", "start_sec": 4.0, "end_sec": 6.0},
                {"chord": "Am", "start_sec": 6.0, "end_sec": 8.0},
            ]
        }

        strategy = KeyDetectionStrategy()
        result = strategy.analyze(signals, params)

        self.assertEqual(result["status"], "success")
        self.assertEqual(result["key_tonic"], "A")
        self.assertEqual(result["key_scale"], "Minor")

    def test_cadence_bonus_does_not_grow_with_song_length(self):
        """同じ進行を繰り返しても、コード進行の点数が曲の長さで膨らまないか"""
        strategy = KeyDetectionStrategy()

        def scores(repeats: int):
            names = ["C", "F", "G", "C"] * repeats
            return strategy._score_chords_for_keys(
                [
                    {"chord": c, "start_sec": float(i), "end_sec": i + 1.0}
                    for i, c in enumerate(names)
                ]
            )

        short, long = scores(10), scores(100)
        for key, value in short.items():
            self.assertAlmostEqual(value, long[key], delta=0.1)

    def _song(self, parts: list[tuple[int, int]]):
        """(半音の移動量, 繰り返し回数) ごとに C-F-G-C (1コード2秒) を並べた曲"""
        names = KeyDetectionStrategy().pitch_classes
        audio, chords, start = [], [], 0.0
        t = np.arange(self.sr * 2) / self.sr
        for shift, repeats in parts:
            for root in [0, 5, 7, 0] * repeats:
                root = (root + shift) % 12
                notes = [36 + root, 60 + root, 64 + root, 67 + root]
                audio.append(
                    0.1
                    * np.sum(
                        [
                            np.sin(2 * np.pi * 440 * 2 ** ((n - 69) / 12) * t)
                            for n in notes
                        ],
                        axis=0,
                    )
                )
                chords.append(
                    {"chord": names[root], "start_sec": start, "end_sec": start + 2}
                )
                start += 2
        signal = AudioSignal(np.concatenate(audio), self.sr, start)
        return {"target": signal}, {"chords": chords}

    def test_modulation_is_reported_as_segments(self):
        """C major から D major への転調を、正しい位置で2区間に分けるか"""
        signals, params = self._song([(0, 5), (2, 5)])
        result = KeyDetectionStrategy().analyze(signals, params)

        segments = result["key_segments"]
        self.assertEqual([s["key"] for s in segments], ["C Major", "D Major"])
        self.assertAlmostEqual(segments[1]["start_sec"], 40.0, delta=2.1)
        self.assertEqual(segments[0]["end_sec"], segments[1]["start_sec"])
        self.assertEqual(result["estimated_key"], "C Major")

        # コード進行がなくても、音だけで落ちずに判定できる
        alone = KeyDetectionStrategy().analyze(signals)
        self.assertEqual(alone["key_segments"][-1]["end_sec"], 80.0)

    def test_song_without_modulation_has_one_segment(self):
        """転調しない曲は、曲全体のキーを1区間で返すか"""
        signals, params = self._song([(0, 8)])
        result = KeyDetectionStrategy().analyze(signals, params)
        self.assertEqual(
            result["key_segments"],
            [{"start_sec": 0.0, "end_sec": 64.0, "key": result["estimated_key"]}],
        )

    def test_relative_keys_are_merged(self):
        """平行調 (C major と A minor) の入れ替わりを転調としないか"""
        scores = np.zeros((20, 24))
        scores[:12, 0] = 5.0
        scores[12:, 21] = 5.0
        self.assertEqual(track_keys(scores, 100.0), [(0.0, 100.0, 0)])


if __name__ == "__main__":
    unittest.main()

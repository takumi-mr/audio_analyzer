import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import soundfile as sf

import evaluate
from model.songformer.runner import run_songformer

BEATS = [0.5 * i for i in range(20)]
CHORUS = [{"start_sec": 10.0, "end_sec": 20.0}]


def prediction(key_a="C Major", key_b="C Major"):
    return {
        "variants": {
            "librosa": {
                "tempo_bpm": 120.0,
                "key": key_a,
                "beats": BEATS,
                "chorus": CHORUS,
            },
            "beat_this": {
                "tempo_bpm": 120.5,
                "beats": BEATS,
                "downbeats": BEATS[::4],
                "chorus": CHORUS,
            },
            "skey": {"key": key_b, "confidence": 0.9},
        },
        "errors": {},
        "seconds": {},
    }


class TestScoring(unittest.TestCase):
    def test_beat_f_measure(self):
        shifted = [t + 0.05 for t in BEATS]
        off = [t + 0.25 for t in BEATS]
        self.assertEqual(evaluate.evaluate_beats(BEATS, shifted), 100.0)
        self.assertEqual(evaluate.evaluate_beats(BEATS, off), 0.0)
        # 倍のテンポで取ると適合率だけが半分になる
        double = [0.25 * i for i in range(40)]
        self.assertAlmostEqual(evaluate.evaluate_beats(BEATS, double), 66.7)

    def test_chorus_free_song(self):
        self.assertEqual(evaluate.score("chorus", [], [])["サビ F1"], 100.0)
        self.assertEqual(evaluate.score("chorus", [], CHORUS)["サビ F1"], 0.0)

    def test_disagreements(self):
        self.assertEqual(evaluate.find_disagreements(prediction()), [])
        self.assertEqual(
            evaluate.find_disagreements(prediction("A Minor", "C Major")), ["key"]
        )
        mixed = prediction()
        mixed["variants"]["beat_this"]["chorus"] = []
        self.assertEqual(evaluate.find_disagreements(mixed), ["chorus"])

    def test_adjacent_choruses_are_merged(self):
        segments = [
            {"label": "verse", "start": 0.0, "end": 5.0},
            {"label": "chorus", "start": 5.0, "end": 9.0},
            {"label": "chorus", "start": 9.0, "end": 12.0},
        ]
        self.assertEqual(
            evaluate.segments_to_chorus(segments), [{"start_sec": 5.0, "end_sec": 12.0}]
        )


class TestLabels(unittest.TestCase):
    def test_verified_fields_survive_and_drive_the_score(self):
        predictions = {"a.wav": prediction("A Minor", "C Major")}
        labels = evaluate.update_labels([], predictions)
        self.assertEqual(labels[0]["key"], "C Major")  # 下書きはモデルの答え
        self.assertEqual(labels[0]["check_first"], ["key"])
        self.assertEqual(evaluate.summarize(labels, predictions)["metrics"], {})

        labels[0].update(key="A Minor", verified=["key"])
        labels = evaluate.update_labels(labels, predictions)
        self.assertEqual(labels[0]["key"], "A Minor")
        self.assertEqual(labels[0]["check_first"], [])
        metrics = evaluate.summarize(labels, predictions)["metrics"]
        self.assertEqual(metrics["キー完全一致"]["librosa"]["mean"], 100.0)
        self.assertEqual(metrics["キー完全一致"]["skey"]["mean"], 0.0)
        self.assertNotIn("beat_this", metrics["キー完全一致"])


class TestCommand(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.songs = Path(self.tmp.name) / "songs"
        self.out = Path(self.tmp.name) / "out"
        (self.songs / "sub").mkdir(parents=True)
        for name in ("a.wav", "sub/b.wav"):
            sf.write(self.songs / name, np.zeros(22050), 22050)

    def run_command(self, result):
        args = [str(self.songs), "-o", str(self.out), "--no-separation"]
        with patch("evaluate.analyze_song", return_value=result) as analyze:
            evaluate.main(args)
        return analyze.call_count

    def test_reuses_results_but_retries_failures(self):
        failed = prediction()
        failed["errors"] = {"beat_this/beat": "offline"}
        self.assertEqual(self.run_command(failed), 2)
        self.assertEqual(self.run_command(prediction()), 2)
        self.assertEqual(self.run_command(prediction()), 0)

        labels = json.loads((self.out / "labels.json").read_text("utf-8"))
        self.assertEqual([x["audio"] for x in labels], ["a.wav", "sub/b.wav"])
        self.assertEqual(labels[0]["beats"], BEATS)
        self.assertTrue((self.out / "clicks/sub/b.wav").exists())
        self.assertIn("2 曲", (self.out / "report.md").read_text("utf-8"))

    def test_songformer_failure_is_reported_per_song(self):
        result = run_songformer(
            {"a": lambda: np.zeros(24000)}, model_dir=str(self.songs)
        )
        self.assertTrue(result["a"]["error"])


if __name__ == "__main__":
    unittest.main()

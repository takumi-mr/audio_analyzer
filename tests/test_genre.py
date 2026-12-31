import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from analyzer.strategy.GenreClassificationStrategy import (
    AUDIOSET_GENRES,
    GenreClassificationStrategy,
)
from model.AudioSignal import AudioSignal

SR = 22050


def tone(seconds: float) -> AudioSignal:
    t = np.arange(int(SR * seconds)) / SR
    data = (0.3 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)
    return AudioSignal(data, SR, seconds)


class TestGenre(unittest.TestCase):
    def test_heuristic_scores_and_timeline(self):
        result = GenreClassificationStrategy("heuristic").analyze({"target": tone(25)})
        scores = [s["score"] for s in result["genre_scores"]]
        self.assertEqual(scores, sorted(scores, reverse=True))
        self.assertLessEqual(sum(scores), 1.01)
        self.assertEqual(result["genre_scores"][0]["genre"], result["detected_genre"])
        self.assertEqual(result["genre_engine"], "heuristic")
        timeline = result["genre_timeline"]
        self.assertEqual(timeline[0]["start_sec"], 0.0)
        self.assertEqual(timeline[-1]["end_sec"], 25)

    def test_auto_falls_back_but_ast_raises(self):
        with patch.object(
            GenreClassificationStrategy, "_load_ast", side_effect=OSError("offline")
        ):
            result = GenreClassificationStrategy("auto").analyze({"target": tone(5)})
            self.assertEqual(result["genre_engine"], "heuristic")
            with self.assertRaises(OSError):
                GenreClassificationStrategy("ast").analyze({"target": tone(5)})

    def test_ast_pipeline_with_fake_model(self):
        """前半Jazz・後半Rockを返す偽モデルで、集計と時系列を検証する"""
        import torch

        labels = [n for names in AUDIOSET_GENRES.values() for n in names]
        calls = []

        class FakeModel:
            class config:
                id2label = dict(enumerate(labels))

            def __call__(self, count):
                logits = torch.full((count, len(labels)), -8.0)
                for row in range(count):
                    name = "Jazz" if len(calls) < 2 else "Rock music"
                    logits[row, labels.index(name)] = 3.0
                    calls.append(name)

                return SimpleNamespace(logits=logits)

        def extractor(clips, **_):
            return {"count": len(clips)}

        with patch.object(
            GenreClassificationStrategy,
            "_load_ast",
            return_value=(extractor, FakeModel()),
        ):
            result = GenreClassificationStrategy("ast").analyze({"target": tone(50)})
        self.assertEqual(result["detected_genre"], "Rock")
        self.assertEqual(
            [s["genre"] for s in result["genre_timeline"]], ["Jazz", "Rock"]
        )
        self.assertEqual(result["genre_timeline"][1]["start_sec"], 20.0)
        self.assertEqual(result["genre_tags"][0]["tag"], "Rock music")

    def test_long_track_windows_are_capped(self):
        spans = list(GenreClassificationStrategy()._windows(3600))
        self.assertEqual(len(spans), GenreClassificationStrategy.MAX_WINDOWS)
        self.assertAlmostEqual(spans[-1][1], 3600)


if __name__ == "__main__":
    unittest.main()

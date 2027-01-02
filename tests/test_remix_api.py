import io
import os
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import soundfile as sf
from fastapi.testclient import TestClient

import remix
import server
from analyzer.strategy.GenreClassificationStrategy import GenreClassificationStrategy

SR = 22050


def wav_bytes(seconds: float = 10.0) -> bytes:
    t = np.arange(int(SR * seconds)) / SR
    beat = np.exp(-(t % 0.5) / 0.03) * np.sin(2 * np.pi * 70 * t)
    chord = sum(np.sin(2 * np.pi * f * t) for f in (261.6, 329.6, 392.0))
    left = 0.3 * beat + 0.1 * chord
    buffer = io.BytesIO()
    sf.write(buffer, np.stack([left, 0.8 * left], axis=1), SR, format="WAV")
    return buffer.getvalue()


class TestRemixApi(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp_dir.cleanup)
        for patcher in (
            patch.object(server, "UPLOAD_DIR", self.temp_dir.name),
            patch.object(
                GenreClassificationStrategy, "_load_ast", side_effect=OSError("offline")
            ),
        ):
            patcher.start()
            self.addCleanup(patcher.stop)
        self.client = TestClient(server.app)

    def test_analyze_remix_and_stream(self):
        analysis = self.client.post(
            "/api/analyze?separation=fast&chord_engine=heuristic",
            files={"file": ("song.wav", wav_bytes(), "audio/wav")},
        ).json()
        self.assertEqual(set(analysis["stems"]), {"drums", "bass", "other"})
        self.assertIn("key_confidence", analysis)

        url = f"/api/tracks/{analysis['track_id']}/remix"
        seen = []
        original = server.GenreTransformer.transform

        def watched(transformer, *args, on_progress, **kwargs):
            def report(stage, done):
                on_progress(stage, done)
                seen.append(self.client.get("/api/progress/remix-1").json())

            return original(transformer, *args, on_progress=report, **kwargs)

        with patch.object(server.GenreTransformer, "transform", watched):
            response = self.client.post(
                url, json={"genre": "dance", "job_id": "remix-1"}
            )
        self.assertEqual(response.status_code, 200)
        # 変換中だけ進み具合を返し、後戻りしない
        labels = list(dict.fromkeys(p["label"] for p in seen))
        self.assertEqual(
            labels, ["テンポを変更中", "音色を変更中", "伴奏を追加中", "音量を調整中"]
        )
        fractions = [p["fraction"] for p in seen]
        self.assertEqual(fractions, sorted(fractions))
        self.assertEqual(self.client.get("/api/progress/remix-1").status_code, 404)
        result = response.json()
        stem = self.client.get(result["stems"]["drums"])
        self.assertEqual(stem.status_code, 200)
        data, rate = sf.read(io.BytesIO(stem.content))
        self.assertEqual(rate, SR)
        self.assertAlmostEqual(len(data) / SR, 10 * result["time_ratio"], delta=0.05)

        # 2回目は再計算せずキャッシュを返す
        with patch.object(server.GenreTransformer, "transform") as transform:
            again = self.client.post(url, json={"genre": "dance"}).json()
            transform.assert_not_called()
        self.assertEqual(again, result)

        self.assertEqual(
            self.client.post(url, json={"genre": "polka"}).status_code, 400
        )
        self.assertEqual(
            self.client.post(url, json={"genre": "dance", "intensity": 2}).status_code,
            422,
        )

    def test_six_stem_model(self):
        """6ステムで解析すると、ギターとピアノも保存して変換できること"""
        used = []

        def fake_apply(separator, signals):
            used.append(separator.model_name)
            mix = signals["target"]
            names = "vocal drums bass other guitar piano other_rest".split()
            return {**signals, **{f"target_{name}": mix for name in names}}

        with patch.object(server.SourceSeparatorFilter, "apply", fake_apply):
            analysis = self.client.post(
                "/api/analyze?separation_model=htdemucs_6s&chord_engine=heuristic",
                files={"file": ("song.wav", wav_bytes(), "audio/wav")},
            ).json()
        self.assertEqual(used, ["htdemucs_6s"])
        names = {"vocals", "drums", "bass", "guitar", "piano", "other"}
        self.assertEqual(set(analysis["stems"]), names)
        result = self.client.post(
            f"/api/tracks/{analysis['track_id']}/remix", json={"genre": "dance"}
        ).json()
        self.assertLessEqual(names, set(result["stems"]))

        response = self.client.post(
            "/api/analyze?separation_model=unknown",
            files={"file": ("song.wav", wav_bytes(1.0), "audio/wav")},
        )
        self.assertEqual(response.status_code, 422)

    def test_unknown_or_unsafe_paths_are_rejected(self):
        for track in ("missing", "..", "%2e%2e", "a%5Cb"):
            response = self.client.post(
                f"/api/tracks/{track}/remix", json={"genre": "dance"}
            )
            self.assertIn(response.status_code, (404, 405))
        response = self.client.get("/api/tracks/%2e%2e/original/drums.flac")
        self.assertEqual(response.status_code, 404)

    def test_presets(self):
        presets = self.client.get("/api/genres").json()
        self.assertIn("lofi", [p["id"] for p in presets])

    def test_index_page(self):
        """ビルド前は手順を案内し、ビルド後はその画面を返すこと"""
        with patch.object(server, "FRONTEND_DIR", self.temp_dir.name):
            response = self.client.get("/")
            self.assertEqual(response.status_code, 503)
            self.assertIn("npm run build", response.text)

            index = os.path.join(self.temp_dir.name, "index.html")
            with open(index, "w", encoding="utf-8") as f:
                f.write("<p>画面</p>")
            response = self.client.get("/")
            self.assertEqual(response.status_code, 200)
            self.assertIn("画面", response.text)

    def test_remix_cli(self):
        source = os.path.join(self.temp_dir.name, "in.wav")
        output = os.path.join(self.temp_dir.name, "out.wav")
        with open(source, "wb") as f:
            f.write(wav_bytes())
        remix.main(
            [
                "-i",
                source,
                "-o",
                output,
                "-g",
                "lofi",
                "--no-separation",
                "--chord-engine",
                "heuristic",
            ]
        )
        data, _ = sf.read(output)
        self.assertEqual(data.shape[1], 2)
        self.assertGreater(np.sqrt(np.mean(data**2)), 0.01)


if __name__ == "__main__":
    unittest.main()

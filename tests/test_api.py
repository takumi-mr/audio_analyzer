import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from fastapi.testclient import TestClient

from model.AudioSignal import AudioSignal

# テストターゲット
from server import AnalysisProgress, app


class TestAPI(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(app)
        self.temp_dir = tempfile.TemporaryDirectory()

    def tearDown(self):
        self.temp_dir.cleanup()

    @patch("server.LibrosaAudioReader.read")
    @patch("server.SourceSeparatorFilter.apply")
    def test_analyze_audio_endpoint(self, mock_separator_apply, mock_reader_read):
        # 1. 各モックの構成
        sr = 22050
        duration = 15.0  # サビ検出に必要な最低長 (16拍以上)
        dummy_signal = AudioSignal(
            data=np.zeros(int(sr * duration)), sample_rate=sr, duration_sec=duration
        )
        mock_reader_read.return_value = dummy_signal

        # separator.apply のモック戻り値
        # target_vocal / target_drums などのキーマッピングをして返す
        seen = []

        def fake_apply(signals):
            seen.append(self.client.get("/api/progress/job-1").json())
            res = dict(signals)
            res["target_vocal"] = dummy_signal
            res["target_drums"] = dummy_signal
            res["target_bass"] = dummy_signal
            res["target_other"] = dummy_signal
            return res

        mock_separator_apply.side_effect = fake_apply

        # 2. ダミーファイルを送信
        dummy_file_content = b"RIFF....WAVEfmt ...."

        response = self.client.post(
            "/api/analyze?job_id=job-1",
            files={"file": ("test.wav", dummy_file_content, "audio/wav")},
        )

        # 3. アサーション
        self.assertEqual(response.status_code, 200)
        result = response.json()

        self.assertEqual(result["status"], "success")
        self.assertIn("tempo_bpm", result)
        self.assertIn("estimated_key", result)
        self.assertIn("chords", result)
        self.assertIn("chorus_sections_rms", result)
        self.assertIn("chorus_sections_vocal", result)
        self.assertIn("chorus_sections_ssm", result)
        self.assertIn("chorus_sections_beat_ssm", result)
        self.assertIn("chorus_sections_repeat", result)
        self.assertIn("audio_url", result)
        self.assertEqual(result["filename"], "test.wav")

        # 解析中だけ進み具合を返す
        self.assertEqual(seen[0]["label"], "音源を分離中")
        self.assertTrue(0 < seen[0]["fraction"] < 0.1)
        self.assertEqual(self.client.get("/api/progress/job-1").status_code, 404)

    def test_progress_uses_weights(self):
        progress = AnalysisProgress()
        first, second, unknown = object(), object(), object()
        progress.plan([(first, "A", 1), (second, "B", 3)])
        progress.start(first)
        self.assertEqual((progress.label, progress.fraction), ("A", 0.0))
        progress.start(second)
        progress.advance(0.5)
        progress.start(unknown)  # 表示しない工程では変わらない
        self.assertEqual((progress.label, progress.fraction), ("B", 0.625))

    def test_unsupported_format(self):
        response = self.client.post(
            "/api/analyze", files={"file": ("test.txt", b"plain text", "text/plain")}
        )
        self.assertEqual(response.status_code, 400)
        self.assertIn("Unsupported file format", response.json()["detail"])


if __name__ == "__main__":
    unittest.main()

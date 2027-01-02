import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
from torch import nn

from analyzer.filter.BandSplitterFilter import BandSplitterFilter
from analyzer.filter.CompressorFilter import CompressorFilter
from analyzer.filter.SourceSeparatorFilter import SourceSeparatorFilter
from analyzer.filter.StemExportFilter import playback_stems
from model.AudioSignal import AudioSignal
from model.scnet.separator import SOURCES, ScnetSeparator


class TestAudioFilters(unittest.TestCase):
    def setUp(self):
        # 1秒分のテスト波形 (50Hz と 1000Hz の重畳信号)
        self.sr = 8000  # テスト用に低めのサンプリングレート
        self.duration = 1.0
        t = np.linspace(0, self.duration, int(self.sr * self.duration), endpoint=False)
        # 低音 50Hz (振幅 0.5) + 高音 1000Hz (振幅 0.5)
        self.data = 0.5 * np.sin(2 * np.pi * 50 * t) + 0.5 * np.sin(
            2 * np.pi * 1000 * t
        )
        self.signal = AudioSignal(
            data=self.data, sample_rate=self.sr, duration_sec=self.duration
        )

    def test_band_splitter_filter(self):
        # 150Hz 遮断の分割フィルター
        filter_splitter = BandSplitterFilter(target_key="target", cutoff_hz=150.0)
        signals = {"target": self.signal}

        result = filter_splitter.apply(signals)

        # 検証
        self.assertIn("target_low", result)
        self.assertIn("target_high", result)

        low_sig = result["target_low"]
        high_sig = result["target_high"]

        self.assertEqual(len(low_sig.data), len(self.data))
        self.assertEqual(len(high_sig.data), len(self.data))

        # ローパスされた低音は 1000Hz がカットされているはず
        # 周波数の簡易推定としてゼロ交差数を数える
        # 50Hz の正弦波は1秒間に100回ゼロ交差する。1000Hzは2000回。
        zcr_low = np.sum(np.diff(np.sign(low_sig.data)) != 0)
        zcr_high = np.sum(np.diff(np.sign(high_sig.data)) != 0)

        self.assertTrue(zcr_low < 150)  # 低周波支配のため交差数は少ない
        self.assertTrue(zcr_high > 1500)  # 高周波支配のため交差数は多い

    def test_compressor_filter(self):
        # 閾値 0.3, ratio 4.0, gain 1.0 (ゲインなし) のコンプレッサー
        filter_comp = CompressorFilter(
            target_key="target", threshold=0.3, ratio=4.0, gain=1.0
        )
        signals = {"target": self.signal}

        result = filter_comp.apply(signals)
        comp_sig = result["target"]

        # 圧縮されているので最大振幅は 1.0 未満になっている
        max_val = np.max(np.abs(comp_sig.data))
        self.assertTrue(max_val < 0.6)
        self.assertTrue(max_val > 0.3)

    def test_source_separator_filter(self):
        filter_sep = SourceSeparatorFilter(target_key="target")
        signals = {"target": self.signal}

        result = filter_sep.apply(signals)

        self.assertIn("target_drums", result)
        self.assertIn("target_vocal", result)
        self.assertEqual(len(result["target_drums"].data), len(self.data))

    def _separate(self, sources: dict[str, float]) -> dict[str, AudioSignal]:
        """各ステムが一定値になる疑似モデルで分離する"""
        separator = SourceSeparatorFilter(model_name="dummy")
        stems = {k: torch.full((2, 100), v) for k, v in sources.items()}
        separator._separator = SimpleNamespace(
            samplerate=self.sr, separate_tensor=lambda wav, sr: (wav, stems)
        )
        return separator.apply({"target": self.signal})

    def test_six_stems_keep_full_accompaniment(self):
        """解析用の other は伴奏全体、再生用の other はギターとピアノを除いた残り"""
        four = {"vocals": 0.1, "drums": 0.2, "bass": 0.3, "other": 0.01}
        result = self._separate({**four, "guitar": 0.02, "piano": 0.04})
        np.testing.assert_allclose(result["target_other"].data, 0.07, atol=1e-6)
        np.testing.assert_allclose(result["target_other_rest"].data, 0.01, atol=1e-6)

        playback = playback_stems(result)
        self.assertEqual(set(playback), {*four, "guitar", "piano"})
        total = sum(s.data.mean() for s in playback.values())
        self.assertAlmostEqual(float(total), 0.67, places=5)

    def test_four_stems_are_unchanged(self):
        result = self._separate(
            {"vocals": 0.1, "drums": 0.2, "bass": 0.3, "other": 0.01}
        )
        self.assertNotIn("target_other_rest", result)
        self.assertIs(playback_stems(result)["other"], result["target_other"])

    def test_scnet_windows_rebuild_full_length(self):
        """窓ごとに分けても、長さ・端・ステムの並びが保たれる (重みは取得しない)"""
        gains = torch.tensor([0.4, 0.3, 0.2, 0.1])

        class FakeModel(nn.Module):
            def forward(self, x):
                return x[:, None] * gains[None, :, None, None]

        rng = np.random.default_rng(0)
        with patch("model.scnet.separator._load_model", return_value=FakeModel()):
            separator = SourceSeparatorFilter(model_name="scnet_xl")
            for seconds in (0.5, 15, 23):  # 窓 (11秒) より短い曲と長い曲
                seen: list[float] = []
                separator.on_progress = seen.append
                stereo = rng.uniform(-0.5, 0.5, (2, int(44100 * seconds)))
                stereo = stereo.astype(np.float32)
                signal = AudioSignal(stereo.mean(axis=0), 44100, seconds, stereo)
                with patch("torch.cuda.is_available", return_value=False):
                    result = separator.apply({"target": signal})
                for name, gain in zip(SOURCES, gains.tolist(), strict=True):
                    key = "vocal" if name == "vocals" else name
                    np.testing.assert_allclose(
                        result[f"target_{key}"].as_stereo(), stereo * gain, atol=1e-5
                    )
                self.assertEqual(seen, sorted(seen))
                self.assertLessEqual(seen[-1], 1.0)
            self.assertIsInstance(separator._separator, ScnetSeparator)

    def test_separation_progress_covers_all_models(self):
        seen = []
        separator = SourceSeparatorFilter(on_progress=seen.append)
        info = {"models": 4, "audio_length": 200, "state": "end"}
        separator._report({**info, "model_idx_in_bag": 0, "segment_offset": 100})
        separator._report({**info, "model_idx_in_bag": 3, "segment_offset": 220})
        separator._report(
            {**info, "model_idx_in_bag": 3, "segment_offset": 0, "state": "start"}
        )
        self.assertEqual(seen, [0.125, 1.0])


if __name__ == "__main__":
    unittest.main()

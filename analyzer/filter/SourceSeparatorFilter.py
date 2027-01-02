from collections.abc import Callable
from typing import Any

import demucs.api
import librosa
import numpy as np
import torch

from analyzer.filter.IAudioFilter import IAudioFilter
from model.AudioSignal import AudioSignal
from model.scnet.separator import ScnetSeparator

SCNET_MODEL = "scnet_xl"
SEPARATION_MODELS = ("htdemucs", "htdemucs_ft", "htdemucs_6s", SCNET_MODEL)
DEFAULT_SEPARATION_MODEL = "htdemucs"

# 分離モデルの出力名 -> シグナル辞書のキー接尾辞
_STEM_SUFFIXES = {
    "vocals": "vocal",
    "drums": "drums",
    "bass": "bass",
    "other": "other",
    "guitar": "guitar",
    "piano": "piano",
}


class SourceSeparatorFilter(IAudioFilter):
    """Demucs または SCNet を用いた高品質なドラム・ボーカル・ベース等の音源分離を行うフィルター

    解析はどのモデルでも `{target}_other` を「伴奏全体」として使う。6ステムのモデル
    (`htdemucs_6s`) ではギターとピアノを足し戻してそろえ、`{target}_guitar` と
    `{target}_piano`、それらを除いた残りの `{target}_other_rest` を別に加える。
    """

    def __init__(
        self,
        target_key: str = "target",
        model_name: str = DEFAULT_SEPARATION_MODEL,
        on_progress: Callable[[float], None] | None = None,
    ):
        """on_progress には、分離の進み具合を 0〜1 で渡す"""
        self.target_key = target_key
        self.model_name = model_name
        self.on_progress = on_progress
        self._separator: Any = None

    def _report(self, info: dict[str, Any]) -> None:
        """分離モデルが断片ごとに渡す情報を進み具合に直す。htdemucs_ft は4つのモデルを順に使う"""
        if self.on_progress is None or info.get("state") != "end":
            return
        done = min(info["segment_offset"] / max(info["audio_length"], 1), 1.0)
        self.on_progress((info["model_idx_in_bag"] + done) / info["models"])

    def apply(self, signals: dict[str, AudioSignal]) -> dict[str, AudioSignal]:
        result_signals = dict(signals)

        signal = result_signals.get(self.target_key)
        if not signal or len(signal.data) == 0:
            return result_signals

        print(
            f"[Filter: SourceSeparator] {self.model_name} を用いて '{self.target_key}' の音源分離を開始します..."
        )

        # CUDAが利用可能か判定
        device = "cuda" if torch.cuda.is_available() else "cpu"

        # 1. Separatorの遅延初期化（初回適用時にモデルのロード/ダウンロードを行う）
        if self._separator is None:
            print(
                f"[Filter: SourceSeparator] モデル '{self.model_name}' をロード中 (デバイス: {device})..."
            )
            # device引数を追加して明示的にGPU/CPUを指定
            if self.model_name == SCNET_MODEL:
                self._separator = ScnetSeparator(device, self._report)
            else:
                self._separator = demucs.api.Separator(
                    model=self.model_name, device=device, callback=self._report
                )
            print("[Filter: SourceSeparator] モデルのロードが完了しました。")

        # 2. 入力信号を2チャンネル(ステレオ)のPyTorchテンソルに変換
        # ステレオ音源は定位を保ったまま分離し、モノラルは左右に複製する
        wav_tensor = torch.from_numpy(signal.as_stereo()).float()

        # 3. 音源分離を実行
        # separate_tensorは自動的に内部でリサンプリングを実行して分離処理を行います
        # 戻り値: (resampled_input_tensor, separated_sources_dict)
        _, separated = self._separator.separate_tensor(
            wav_tensor, sr=signal.sample_rate
        )

        # 4. 伴奏をほかのモデルとそろえる
        stems = {_STEM_SUFFIXES[name]: stem.cpu() for name, stem in separated.items()}
        parts = [stems[name] for name in ("guitar", "piano") if name in stems]
        if parts:
            stems["other_rest"] = stems["other"]
            stems["other"] = stems["other"] + sum(parts)

        # 5. 各ステムを元のサンプリング周波数にリサンプリングしてAudioSignalとして格納
        target_sr = signal.sample_rate
        model_sr = self._separator.samplerate

        for suffix, stem in stems.items():
            output_key = f"{self.target_key}_{suffix}"
            stem_stereo = stem.numpy()
            if model_sr != target_sr:
                stem_stereo = librosa.resample(
                    stem_stereo, orig_sr=model_sr, target_sr=target_sr
                )
            stem_stereo = stem_stereo.astype(np.float32)

            duration = stem_stereo.shape[1] / target_sr
            result_signals[output_key] = AudioSignal(
                data=stem_stereo.mean(axis=0),
                sample_rate=target_sr,
                duration_sec=duration,
                stereo=stem_stereo,
            )
            print(
                f"[Filter: SourceSeparator] 分離完了: '{output_key}' (長さ: {duration:.2f}秒)"
            )

        return result_signals

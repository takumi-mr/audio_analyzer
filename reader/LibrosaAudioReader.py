import os
import subprocess
import tempfile

import librosa
import numpy as np
import soundfile as sf

from model.AudioSignal import AudioSignal
from reader.IAudioReader import IAudioReader


class LibrosaAudioReader(IAudioReader):
    """librosaを使用した汎用的な音声ファイル読み込みの実装 (MP3, WAV, OGG等対応)"""

    def read(self, filepath: str) -> AudioSignal:
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"Audio file not found: {filepath}")

        print(f"[Reader] {filepath} から音響データを読み込みます(librosa使用)...")
        # sr=None で元のサンプリングレートを保持。解析用モノラルと再生用ステレオを両方持つ
        try:
            raw, sr = librosa.load(filepath, sr=None, mono=False)
        except sf.LibsndfileError:
            # libsndfile が扱えない形式 (M4A/AAC等) は ffmpeg で WAV に変換して読む
            raw, sr = self._load_via_ffmpeg(filepath)

        stereo = None
        if raw.ndim == 2:
            data = raw.mean(axis=0)
            if raw.shape[0] >= 2:
                stereo = np.ascontiguousarray(raw[:2])
        else:
            data = raw
        duration = float(librosa.get_duration(y=data, sr=sr))
        return AudioSignal(
            data=data, sample_rate=int(sr), duration_sec=duration, stereo=stereo
        )

    @staticmethod
    def _load_via_ffmpeg(filepath: str) -> tuple[np.ndarray, float]:
        with tempfile.TemporaryDirectory() as tmp:
            wav_path = os.path.join(tmp, "decoded.wav")
            try:
                subprocess.run(
                    ["ffmpeg", "-v", "error", "-i", filepath, "-ac", "2", wav_path],
                    check=True,
                    capture_output=True,
                    stdin=subprocess.DEVNULL,
                )
            except FileNotFoundError as e:
                raise RuntimeError(
                    "この形式の読み込みには ffmpeg のインストールが必要です。"
                ) from e
            except subprocess.CalledProcessError as e:
                detail = e.stderr.decode(errors="replace").strip()
                raise RuntimeError(f"音声をデコードできませんでした: {detail}") from e
            return librosa.load(wav_path, sr=None, mono=False)

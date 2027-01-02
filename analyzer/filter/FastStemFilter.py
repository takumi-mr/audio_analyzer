import numpy as np
from scipy.signal import butter, sosfiltfilt

from analyzer.filter.IAudioFilter import IAudioFilter
from analyzer.hpss import percussive_audio
from model.AudioSignal import AudioSignal


class FastStemFilter(IAudioFilter):
    """
    Demucsを使わない軽量な簡易ステム分割フィルター。

    HPSSで打楽器と調波成分に分け、調波成分をさらに低域(bass)とそれ以外(other)に分ける。
    ボーカルは分離できないため target_vocal は作らず、other に含まれる。
    3ステムを足し合わせると元の音源に一致する。
    """

    def __init__(self, target_key: str = "target", bass_cutoff_hz: float = 180.0):
        self.target_key = target_key
        self.bass_cutoff_hz = bass_cutoff_hz

    def apply(self, signals: dict[str, AudioSignal]) -> dict[str, AudioSignal]:
        result = dict(signals)
        signal = result.get(self.target_key)
        if not signal or len(signal.data) == 0:
            return result

        print("[Filter: FastStem] HPSSによる簡易ステム分割を実行中...")
        mix = signal.as_stereo().astype(np.float32)
        sr = signal.sample_rate
        drums = np.stack([percussive_audio(ch, margin=1.5) for ch in mix])
        harmonic = mix - drums
        sos = butter(2, self.bass_cutoff_hz, "lowpass", fs=sr, output="sos")
        padlen = min(int(sr * 0.05), mix.shape[1] - 1)
        bass = sosfiltfilt(sos, harmonic, axis=1, padlen=padlen)

        for name, stem in (
            ("drums", drums),
            ("bass", bass),
            ("other", harmonic - bass),
        ):
            stereo = stem.astype(np.float32)
            result[f"{self.target_key}_{name}"] = AudioSignal(
                data=stereo.mean(axis=0),
                sample_rate=sr,
                duration_sec=signal.duration_sec,
                stereo=stereo,
            )
        return result

from analyzer.filter.IAudioFilter import IAudioFilter
from analyzer.hpss import harmonic_audio
from model.AudioSignal import AudioSignal


class HarmonicSeparationFilter(IAudioFilter):
    """
    HPSS (Harmonic-Percussive Source Separation) を用いて、
    楽曲から打楽器成分を分離し、調波成分（コードやメロディ）を抽出するフィルター

    調波成分は、分離した伴奏やボーカルがないときの代わりに使う。両方そろっていれば
    どの strategy も使わないため、計算を省く。
    """

    def apply(self, signals: dict[str, AudioSignal]) -> dict[str, AudioSignal]:
        # ベースとなる対象シグナルを取得
        target_key = "target"
        if target_key not in signals:
            return signals  # 処理対象がなければそのまま返す

        if {"target_other", "target_vocal"} <= signals.keys():
            return signals

        signal = signals[target_key]
        print("[Filter: HPSS] 打楽器成分を分離し、調波成分(Harmonic)を抽出中...")

        # HPSSの実行。marginを少し(例:1.2)設定すると分離がより強めにかかります
        harmonic_data = harmonic_audio(signal.data, margin=1.2)

        # 抽出した調波成分を 'target_harmonic' としてシグナル辞書に追加
        signals["target_harmonic"] = AudioSignal(
            data=harmonic_data,
            sample_rate=signal.sample_rate,
            duration_sec=signal.duration_sec,
        )

        return signals

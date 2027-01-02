from collections.abc import Iterator
from typing import Any

import librosa
import numpy as np

from analyzer.hpss import hpss
from analyzer.IAnalysisStrategy import IAnalysisStrategy
from model.AudioSignal import AudioSignal

AST_MODEL_ID = "MIT/ast-finetuned-audioset-10-10-0.4593"

# AudioSet のラベル -> 表示用ジャンル。下位ラベルもまとめて親ジャンルの根拠にする
AUDIOSET_GENRES: dict[str, tuple[str, ...]] = {
    "Pop": ("Pop music",),
    "Rock": (
        "Rock music", "Punk rock", "Grunge", "Progressive rock",
        "Rock and roll", "Psychedelic rock",
    ),
    "Metal": ("Heavy metal",),
    "Hip Hop": ("Hip hop music", "Rapping", "Beatboxing"),
    "R&B / Soul": ("Rhythm and blues", "Soul music"),
    "Funk / Disco": ("Funk", "Disco"),
    "Dance": (
        "House music", "Techno", "Dubstep", "Drum and bass",
        "Electronic dance music", "Trance music",
    ),
    "Electronic": ("Electronic music", "Electronica"),
    "Ambient": ("Ambient music", "New-age music"),
    "Jazz": ("Jazz", "Swing music"),
    "Blues": ("Blues",),
    "Classical": ("Classical music", "Opera", "Orchestra"),
    "Country / Folk": ("Country", "Bluegrass", "Folk music"),
    "Latin": ("Music of Latin America", "Salsa music", "Flamenco"),
    "Reggae": ("Reggae", "Ska", "Dub"),
}  # fmt: skip

# ルールベース用の典型値: 特徴量 -> (中心, 許容幅)
#   tempo: BPM / centroid: 明るさ(Hz) / flatness: ノイズ感(log10)
#   percussive: 打楽器成分の比率 / low: 150Hz未満の比率 / dynamics: 音量変動(dB)
FEATURE_PROFILES: dict[str, dict[str, tuple[float, float]]] = {
    "Dance": {
        "tempo": (126, 9), "centroid": (2600, 900), "flatness": (-2.2, 0.8),
        "percussive": (0.40, 0.14), "low": (0.45, 0.18), "dynamics": (3.0, 2.0),
    },
    "Hip Hop": {
        "tempo": (90, 14), "centroid": (2000, 800), "flatness": (-2.5, 0.8),
        "percussive": (0.38, 0.14), "low": (0.60, 0.17), "dynamics": (3.5, 2.0),
    },
    "Rock": {
        "tempo": (125, 28), "centroid": (2900, 800), "flatness": (-1.9, 0.6),
        "percussive": (0.30, 0.12), "low": (0.22, 0.14), "dynamics": (3.0, 2.0),
    },
    "Metal": {
        "tempo": (145, 30), "centroid": (3500, 800), "flatness": (-1.5, 0.5),
        "percussive": (0.32, 0.12), "low": (0.18, 0.12), "dynamics": (2.0, 1.5),
    },
    "Pop": {
        "tempo": (112, 20), "centroid": (2300, 700), "flatness": (-2.5, 0.7),
        "percussive": (0.26, 0.11), "low": (0.33, 0.15), "dynamics": (4.0, 2.0),
    },
    "Funk / Disco": {
        "tempo": (112, 10), "centroid": (2500, 700), "flatness": (-2.3, 0.7),
        "percussive": (0.36, 0.12), "low": (0.38, 0.15), "dynamics": (4.0, 2.0),
    },
    "Jazz": {
        "tempo": (125, 40), "centroid": (1500, 550), "flatness": (-3.1, 0.7),
        "percussive": (0.17, 0.09), "low": (0.30, 0.15), "dynamics": (5.5, 2.2),
    },
    "Classical": {
        "tempo": (100, 40), "centroid": (1200, 500), "flatness": (-3.9, 0.8),
        "percussive": (0.06, 0.05), "low": (0.12, 0.12), "dynamics": (8.0, 3.0),
    },
    "Ambient": {
        "tempo": (80, 35), "centroid": (900, 500), "flatness": (-3.9, 0.9),
        "percussive": (0.05, 0.05), "low": (0.35, 0.22), "dynamics": (3.0, 2.0),
    },
}  # fmt: skip


class GenreClassificationStrategy(IAnalysisStrategy):
    """
    ジャンルを順位付きスコアと時系列で推定する戦略。

    engine:
      - "ast":       AudioSetで学習済みの Audio Spectrogram Transformer
      - "heuristic": 音響特徴量と典型値の近さによるルールベース (目安程度の精度)
      - "auto":      ast を試し、利用できなければ heuristic に切り替える
    """

    WINDOW_SEC = 10.0
    MAX_WINDOWS = 30  # 長い曲は等間隔に間引いてCPUでも現実的な時間に収める

    _model_cache: tuple[Any, Any] | None = None

    def __init__(self, engine: str = "auto") -> None:
        if engine not in ("auto", "ast", "heuristic"):
            raise ValueError(f"Unknown genre engine: {engine}")
        self.engine = engine

    def analyze(
        self, signals: dict[str, AudioSignal], params: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        signal = signals.get("target") if signals else None
        if not signal or len(signal.data) == 0:
            return {"status": "error", "message": "No audio signal available."}

        print("[Strategy: Genre] 音響特徴量を抽出してジャンルを特定中...")
        features, frames = self._extract_features(signal, params or {})

        scored = None
        engine = "heuristic"
        if self.engine != "heuristic":
            try:
                scored = self._score_with_ast(signal)
                engine = "ast"
            except Exception as e:
                if self.engine == "ast":
                    raise
                print(
                    "[Strategy: Genre] ASTモデルを利用できないため、"
                    f"ルールベース判定に切り替えます ({type(e).__name__})"
                )
        if scored is None:
            scored = self._score_with_profiles(features["tempo_bpm"], frames)
        windows, tags = scored

        overall = self._average([scores for _, _, scores in windows])
        genre, confidence = next(iter(overall.items()))
        print(f"  - 推定ジャンル: {genre} ({confidence:.0%}, engine={engine})")
        return {
            "status": "success",
            "detected_genre": genre,
            "confidence": round(confidence, 2),
            "genre_confidence": round(confidence, 2),
            "genre_engine": engine,
            "genre_scores": [
                {"genre": g, "score": round(s, 3)} for g, s in list(overall.items())[:6]
            ],
            "genre_tags": tags,
            "genre_timeline": self._timeline(windows, signal.duration_sec),
            "extracted_features": features,
        }

    # ------------------------------------------------------------ 学習済みモデル

    @classmethod
    def _load_ast(cls) -> tuple[Any, Any]:
        if cls._model_cache is None:
            import torch
            from transformers import (
                ASTFeatureExtractor,
                ASTForAudioClassification,
            )

            print(f"[Strategy: Genre] モデル '{AST_MODEL_ID}' をロード中...")
            extractor = ASTFeatureExtractor.from_pretrained(AST_MODEL_ID)
            model: Any = ASTForAudioClassification.from_pretrained(AST_MODEL_ID)
            device = "cuda" if torch.cuda.is_available() else "cpu"
            cls._model_cache = (extractor, model.eval().to(device))
        return cls._model_cache

    def _score_with_ast(
        self, signal: AudioSignal
    ) -> tuple[list[tuple[float, float, dict[str, float]]], list[dict[str, Any]]]:
        import torch

        extractor, model = self._load_ast()
        sr = 16000
        audio = librosa.resample(
            np.asarray(signal.data, dtype=np.float32),
            orig_sr=signal.sample_rate,
            target_sr=sr,
        )
        spans = list(self._windows(len(audio) / sr))
        outputs = []
        with torch.no_grad():
            for i in range(0, len(spans), 4):
                clips = [audio[int(s * sr) : int(e * sr)] for s, e in spans[i : i + 4]]
                inputs = extractor(clips, sampling_rate=sr, return_tensors="pt")
                if str(getattr(model, "device", "cpu")) != "cpu":
                    inputs = inputs.to(model.device)
                outputs.append(torch.sigmoid(model(**inputs).logits).cpu().numpy())
        probs = np.concatenate(outputs)

        index = {label: i for i, label in model.config.id2label.items()}
        windows = [
            (start, end, self._group_labels(dict(zip(index, row, strict=True))))
            for (start, end), row in zip(
                spans, probs[:, list(index.values())], strict=True
            )
        ]
        known = [name for names in AUDIOSET_GENRES.values() for name in names]
        mean = probs.mean(axis=0)
        ranked = sorted(
            ((n, float(mean[index[n]])) for n in known if n in index),
            key=lambda item: -item[1],
        )
        tags = [{"tag": n, "score": round(p, 3)} for n, p in ranked[:5] if p >= 0.02]
        return windows, tags

    @staticmethod
    def _group_labels(probabilities: dict[str, float]) -> dict[str, float]:
        """ラベルごとの独立確率を、合計1のジャンル分布にまとめる"""
        raw = {
            genre: max(float(probabilities.get(label, 0.0)) for label in labels)
            for genre, labels in AUDIOSET_GENRES.items()
        }
        total = sum(raw.values()) or 1.0
        return {g: v / total for g, v in raw.items()}

    # ------------------------------------------------------------ ルールベース

    def _extract_features(
        self, signal: AudioSignal, params: dict[str, Any]
    ) -> tuple[dict[str, float], dict[str, np.ndarray]]:
        """曲全体の代表値と、時系列判定に使うフレーム単位の特徴量を返す"""
        sr = 22050
        y = np.asarray(signal.data, dtype=np.float32)
        if signal.sample_rate != sr:
            y = librosa.resample(y, orig_sr=signal.sample_rate, target_sr=sr)
        tempo = float(params.get("tempo_bpm") or 0) or self._detect_bpm(y, sr)

        spec = np.abs(librosa.stft(y))
        harmonic, percussive = hpss(spec)
        power = spec**2
        total = power.sum(axis=0)
        frames = {
            "centroid": librosa.feature.spectral_centroid(S=spec, sr=sr)[0],
            "flatness": librosa.feature.spectral_flatness(S=spec)[0],
            "zcr": librosa.feature.zero_crossing_rate(y=y)[0],
            "rolloff": librosa.feature.spectral_rolloff(
                S=spec, sr=sr, roll_percent=0.85
            )[0],
            "power": total,
            "harmonic": (harmonic**2).sum(axis=0),
            "percussive": (percussive**2).sum(axis=0),
            "low": power[librosa.fft_frequencies(sr=sr) < 150].sum(axis=0),
        }
        summary = self._summarize(frames)
        return {
            "tempo_bpm": round(tempo, 1),
            "spectral_centroid_hz": round(float(frames["centroid"].mean()), 1),
            "zero_crossing_rate": round(float(frames["zcr"].mean()), 4),
            "spectral_flatness": round(float(frames["flatness"].mean()), 6),
            "spectral_rolloff_hz": round(float(frames["rolloff"].mean()), 1),
            "percussive_ratio": round(summary["percussive"], 3),
            "low_band_ratio": round(summary["low"], 3),
            "dynamics_db": round(summary["dynamics"], 1),
        }, frames

    @staticmethod
    def _summarize(frames: dict[str, np.ndarray]) -> dict[str, float]:
        # 無音部分は特徴量が意味を持たないため除外する
        power = frames["power"]
        audible = power > max(float(power.max(initial=0.0)) * 1e-5, 1e-10)
        if not audible.any():
            audible = np.ones_like(power, dtype=bool)
        energy = float(power[audible].sum()) + 1e-12
        hp_energy = float((frames["harmonic"] + frames["percussive"])[audible].sum())
        return {
            "centroid": float(frames["centroid"][audible].mean()),
            "flatness": float(np.log10(frames["flatness"][audible].mean() + 1e-7)),
            "percussive": float(frames["percussive"][audible].sum())
            / (hp_energy + 1e-12),
            "low": float(frames["low"][audible].sum()) / energy,
            "dynamics": float(np.std(10 * np.log10(power[audible] + 1e-12))),
        }

    def _score_with_profiles(
        self, tempo: float, frames: dict[str, np.ndarray]
    ) -> tuple[list[tuple[float, float, dict[str, float]]], list[dict[str, Any]]]:
        rate = 22050 / 512
        count = len(frames["power"])
        windows = []
        for start, end in self._windows(count / rate):
            part = slice(int(start * rate), max(int(end * rate), int(start * rate) + 1))
            values = self._summarize({k: v[part] for k, v in frames.items()})
            windows.append((start, end, self._match_profiles(tempo, values)))
        return windows, []

    @staticmethod
    def _match_profiles(tempo: float, values: dict[str, float]) -> dict[str, float]:
        """典型値からの距離をスコア化し、softmaxで合計1の分布にする"""
        names = list(FEATURE_PROFILES)
        distances = []
        for name in names:
            profile = FEATURE_PROFILES[name]
            center, width = profile["tempo"]
            # テンポは倍・半テンの誤検出がありうるため、最も近い解釈を使う (その分は減点)
            costs = [
                min(((tempo * factor - center) / width) ** 2, 9.0) + penalty
                for factor, penalty in ((1.0, 0.0), (0.5, 1.0), (2.0, 1.0))
            ]
            distance = min(costs)
            for key, (center, width) in profile.items():
                if key != "tempo":
                    distance += min(((values[key] - center) / width) ** 2, 9.0)
            distances.append(distance)
        # 特徴量同士は独立ではなく典型値も目安なので、確信度が過大にならないよう分布を緩める
        logits = -0.2 * np.array(distances)
        weights = np.exp(logits - logits.max())
        weights /= weights.sum()
        return dict(zip(names, weights.tolist(), strict=True))

    # ------------------------------------------------------------ 集計

    def _windows(self, duration: float) -> Iterator[tuple[float, float]]:
        count = max(1, round(duration / self.WINDOW_SEC))
        step = duration / count
        picks = np.unique(
            np.linspace(0, count - 1, min(count, self.MAX_WINDOWS)).round().astype(int)
        )
        for i in picks:
            yield i * step, (i + 1) * step

    @staticmethod
    def _average(items: list[dict[str, float]]) -> dict[str, float]:
        mean = {g: float(np.mean([i[g] for i in items])) for g in items[0]}
        return dict(sorted(mean.items(), key=lambda item: -item[1]))

    @staticmethod
    def _timeline(
        windows: list[tuple[float, float, dict[str, float]]], duration: float
    ) -> list[dict[str, Any]]:
        """窓ごとの1位ジャンルを、同じジャンルが続く区間にまとめる"""
        merged: list[dict[str, Any]] = []
        for start, _, scores in windows:
            genre = max(scores, key=lambda g: scores[g])
            if merged and merged[-1]["genre"] == genre:
                merged[-1]["_scores"].append(scores[genre])
            else:
                if merged:
                    merged[-1]["end_sec"] = round(start, 2)
                merged.append(
                    {
                        "start_sec": round(start, 2),
                        "end_sec": round(duration, 2),
                        "genre": genre,
                        "_scores": [scores[genre]],
                    }
                )
        for section in merged:
            section["score"] = round(float(np.mean(section.pop("_scores"))), 3)
        return merged

    @staticmethod
    def _detect_bpm(y: np.ndarray, sr: int) -> float:
        tempo, _ = librosa.beat.beat_track(y=y, sr=sr)
        return float(np.atleast_1d(tempo)[0])

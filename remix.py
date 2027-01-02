import argparse
import sys

import soundfile as sf

from analyzer.filter.FastStemFilter import FastStemFilter
from analyzer.filter.SourceSeparatorFilter import (
    DEFAULT_SEPARATION_MODEL,
    SEPARATION_MODELS,
    SourceSeparatorFilter,
)
from analyzer.filter.StemExportFilter import playback_stems
from analyzer.strategy.BeatThisStrategy import BeatThisStrategy
from analyzer.strategy.ChordEstimationStrategy import ChordEstimationStrategy
from analyzer.strategy.ChorusDetectionRepeatStrategy import (
    ChorusDetectionRepeatStrategy,
)
from analyzer.strategy.KeyDetectionStrategy import KeyDetectionStrategy
from analyzer.strategy.SimpleBeatStrategy import SimpleBeatStrategy
from effect.GenreTransformer import GenreTransformer
from effect.presets import PRESETS
from reader.LibrosaAudioReader import LibrosaAudioReader
from writer.console import tolerate_unencodable_output


def main(cli_args: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="楽曲を別ジャンル風にリミックスする")
    parser.add_argument("-i", "--input", required=True, help="入力音声ファイル")
    parser.add_argument("-o", "--output", default="remix.wav", help="出力WAV/FLAC")
    parser.add_argument(
        "-g",
        "--genre",
        required=True,
        choices=list(PRESETS),
        help=" / ".join(f"{p.id}: {p.description}" for p in PRESETS.values()),
    )
    parser.add_argument(
        "--intensity", type=float, default=1.0, help="変換の強さ 0.0〜1.0"
    )
    parser.add_argument(
        "--no-separation",
        action="store_true",
        help="Demucsの代わりに軽量な簡易ステム分割を使う (歌は伴奏と一体のまま)",
    )
    parser.add_argument(
        "--separation-model",
        choices=SEPARATION_MODELS,
        default=DEFAULT_SEPARATION_MODEL,
        help="音源分離のモデル (htdemucs_ft: 4ステム・約4倍の時間, htdemucs_6s: ギターとピアノも分ける。既定: %(default)s)",
    )
    parser.add_argument(
        "--chord-engine", choices=["hybrid", "btc", "heuristic"], default="hybrid"
    )
    parser.add_argument(
        "--beat-engine",
        choices=["librosa", "beat_this"],
        default="beat_this",
        help="拍の検出方式 (beat_this: 学習済みモデル。小節頭も使い、使えなければ librosa で代替する)",
    )
    args = parser.parse_args(cli_args)
    if not 0.0 <= args.intensity <= 1.0:
        parser.error("--intensity は 0.0〜1.0 で指定してください")

    try:
        signals = {"target": LibrosaAudioReader().read(args.input)}
        if args.no_separation:
            signals = FastStemFilter().apply(signals)
        else:
            signals = SourceSeparatorFilter(model_name=args.separation_model).apply(
                signals
            )

        tracker = (
            BeatThisStrategy(fallback=SimpleBeatStrategy())
            if args.beat_engine == "beat_this"
            else SimpleBeatStrategy()
        )
        beat = tracker.analyze(signals)
        info = {**beat}
        info.update(ChordEstimationStrategy(args.chord_engine).analyze(signals, info))
        info.update(
            KeyDetectionStrategy().analyze(signals, info)
        )  # 転調をサビ検出に使う
        info.update(ChorusDetectionRepeatStrategy().analyze(signals, info))
        result = GenreTransformer().transform(
            {
                name: signal.as_stereo()
                for name, signal in playback_stems(signals).items()
            },
            signals["target"].sample_rate,
            args.genre,
            chords=info.get("chords"),
            chorus_sections=info.get("chorus_sections_repeat"),
            tempo_bpm=beat.get("tempo_bpm"),
            intensity=args.intensity,
            beat_times=beat.get("beat_times"),
            downbeat_times=beat.get("downbeat_times"),
        )
        sf.write(args.output, sum(result.stems.values()).T, result.sample_rate)  # type: ignore[union-attr]
    except Exception as e:
        print(f"Error: 変換中にエラーが発生しました: {e}", file=sys.stderr)
        sys.exit(1)
    print(f"\n>>> {args.output} に書き出しました ({result.tempo_bpm} BPM)")


if __name__ == "__main__":
    tolerate_unencodable_output()
    main()

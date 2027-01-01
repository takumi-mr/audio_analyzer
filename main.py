import argparse
import sys

from analyzer.AudioAnalyzer import AudioAnalyzer
from analyzer.filter.BandSplitterFilter import BandSplitterFilter
from analyzer.filter.CompressorFilter import CompressorFilter

# フィルターのインポート
from analyzer.filter.IAudioFilter import IAudioFilter
from analyzer.filter.SourceSeparatorFilter import (
    DEFAULT_SEPARATION_MODEL,
    SEPARATION_MODELS,
    SourceSeparatorFilter,
)
from analyzer.IAnalysisStrategy import IAnalysisStrategy
from analyzer.strategy.AudioSimilarityStrategy import AudioSimilarityStrategy
from analyzer.strategy.BeatThisStrategy import BeatThisStrategy
from analyzer.strategy.BTCChordEstimationStrategy import BTCChordEstimationStrategy
from analyzer.strategy.ChordEstimationStrategy import (
    DEFAULT_BASS_WEIGHT,
    ChordEstimationStrategy,
)
from analyzer.strategy.ChorusDetectionBeatSSMStrategy import (
    ChorusDetectionBeatSSMStrategy,
)
from analyzer.strategy.ChorusDetectionRepeatStrategy import (
    ChorusDetectionRepeatStrategy,
)
from analyzer.strategy.ChorusDetectionStrategy import ChorusDetectionStrategy
from analyzer.strategy.GenreClassificationStrategy import GenreClassificationStrategy
from analyzer.strategy.KeyDetectionStrategy import KeyDetectionStrategy
from analyzer.strategy.SimpleBeatStrategy import SimpleBeatStrategy
from analyzer.strategy.SKeyStrategy import SKeyStrategy
from analyzer.strategy.SlidingWindowBeatStrategy import SlidingWindowBeatStrategy
from reader.LibrosaAudioReader import LibrosaAudioReader
from writer.console import tolerate_unencodable_output
from writer.JsonResultWriter import JsonResultWriter


def main(cli_args: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Audio Analyzer Command Line Interface - BPM、キー、コード進行、サビ、類似度、ジャンル等の統合音声解析ツール"
    )
    parser.add_argument(
        "-i",
        "--input",
        required=True,
        help="解析対象の音声ファイルパス (WAV, MP3, FLAC, OGG等)",
    )
    parser.add_argument(
        "-o",
        "--output",
        default="result.json",
        help="解析結果を出力するJSONファイルパス (デフォルト: result.json)",
    )
    parser.add_argument(
        "-s",
        "--strategies",
        nargs="+",
        choices=[
            "beat",
            "sliding-beat",
            "key",
            "chord",
            "chord-btc",
            "chorus",
            "chorus-beat-ssm",
            "chorus-repeat",
            "genre",
            "similarity",
            "all",
        ],
        default=["all"],
        help="実行する解析戦略を指定します (複数指定可能、デフォルト: all)",
    )
    parser.add_argument(
        "--chord-engine",
        choices=["hybrid", "btc", "heuristic"],
        default="hybrid",
        help="コード認識エンジン (hybrid: BTC Transformer + YIN [推奨], btc: BTC単体, heuristic: ルールベースHMM)",
    )
    parser.add_argument(
        "--chord-bass-weight",
        type=float,
        default=DEFAULT_BASS_WEIGHT,
        help="コードのルートをベースに寄せる強さ (既定: %(default)s。上げるとベースの動きに合わせて細かく変わる。btc では無効)",
    )
    parser.add_argument(
        "--genre-engine",
        choices=["auto", "ast", "heuristic"],
        default="auto",
        help="ジャンル推定エンジン (auto: 学習済みASTを試し不可ならルールベース, ast: AST固定, heuristic: ルールベース固定)",
    )
    parser.add_argument(
        "--beat-engine",
        choices=["librosa", "beat_this"],
        default="beat_this",
        help="拍の検出方式 (beat_this: 学習済みモデル。拍と小節頭を全解析で共有し、使えなければ librosa で代替する)",
    )
    parser.add_argument(
        "--key-engine",
        choices=["rules", "skey"],
        default="rules",
        help="キー推定の方式 (skey: 学習済みモデル S-KEY)",
    )
    parser.add_argument(
        "-r",
        "--reference",
        help="類似度計算(similarity)時に比較対象とする参照音声ファイルパス",
    )
    parser.add_argument(
        "--no-separation",
        action="store_true",
        help="DemucsによるAI音源分離フィルターをスキップします",
    )
    parser.add_argument(
        "--separation-model",
        choices=SEPARATION_MODELS,
        default=DEFAULT_SEPARATION_MODEL,
        help="音源分離のモデル (htdemucs_ft: 4ステム・約4倍の時間, htdemucs_6s: ギターとピアノも分ける。既定: %(default)s)",
    )
    parser.add_argument(
        "--cutoff",
        type=float,
        default=150.0,
        help="ドラム低域抽出用フィルターのカットオフ周波数 (Hz, デフォルト: 150.0)",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.2,
        help="アタック音強調用コンプレッサーの閾値 (デフォルト: 0.2)",
    )
    parser.add_argument(
        "--ratio",
        type=float,
        default=3.0,
        help="アタック音強調用コンプレッサーのレシオ (デフォルト: 3.0)",
    )

    args = parser.parse_args(cli_args)

    # インフラ層のセットアップ
    reader = LibrosaAudioReader()
    file_writer = JsonResultWriter()

    # フィルターチェーンの構築
    filters: list[IAudioFilter] = []
    if not args.no_separation:
        # Demucsによる音源分離を適用
        filters.append(
            SourceSeparatorFilter(target_key="target", model_name=args.separation_model)
        )

    # ドラム/低域アタック強調フィルター
    filters.append(BandSplitterFilter(target_key="target_drums", cutoff_hz=args.cutoff))
    filters.append(
        CompressorFilter(
            target_key="target_drums_low", threshold=args.threshold, ratio=args.ratio
        )
    )

    # 解析戦略の解決
    strategy_mapping = {
        "beat": lambda: (
            BeatThisStrategy(fallback=SimpleBeatStrategy())
            if args.beat_engine == "beat_this"
            else SimpleBeatStrategy()
        ),
        "sliding-beat": SlidingWindowBeatStrategy,
        "key": SKeyStrategy if args.key_engine == "skey" else KeyDetectionStrategy,
        "chord": lambda: ChordEstimationStrategy(
            engine=args.chord_engine, bass_weight=args.chord_bass_weight
        ),
        "chord-btc": BTCChordEstimationStrategy,
        "chorus": ChorusDetectionStrategy,
        "chorus-beat-ssm": ChorusDetectionBeatSSMStrategy,
        "chorus-repeat": ChorusDetectionRepeatStrategy,
        "genre": lambda: GenreClassificationStrategy(engine=args.genre_engine),
    }

    selected_keys = list(args.strategies)
    if "all" in selected_keys:
        # similarity 以外のすべてを有効化 (chord を key より前に実行して理論連携)
        selected_keys = ["beat", "chord", "key", "chorus-repeat", "genre"]

    # 重複排除（順序保持）
    seen: set = set()
    selected_keys = [k for k in selected_keys if not (k in seen or seen.add(k))]

    uses_beats = {
        "beat",
        "sliding-beat",
        "chord",
        "chord-btc",
        "chorus-beat-ssm",
        "chorus-repeat",
    }
    if args.beat_engine == "beat_this" and uses_beats & set(selected_keys):
        # 拍を共有するため必ず最初に実行する
        selected_keys = ["beat", *(k for k in selected_keys if k != "beat")]

    input_paths = {"target": args.input}

    # 類似度計算用（reference）の指定がある場合
    if "similarity" in selected_keys:
        if not args.reference:
            print(
                "Error: similarity 戦略の実行には --reference (-r) オプションが必須です。",
                file=sys.stderr,
            )
            sys.exit(1)
        input_paths["reference"] = args.reference

    # 実行する戦略リストを構築
    strategies: list[IAnalysisStrategy] = []
    for key in selected_keys:
        if key == "similarity":
            strategies.append(AudioSimilarityStrategy())
        else:
            strategies.append(strategy_mapping[key]())

    # 解析器の初期化
    analyzer = AudioAnalyzer(reader, file_writer, SimpleBeatStrategy(), filters=filters)

    # 一括実行 (読込・フィルタが1回のみ走る)
    print(f"\n>>> 解析を一括実行中: {selected_keys}")
    try:
        analyzer.process_multi(input_paths, strategies, args.output)
    except Exception as e:
        print(f"Error: 解析の実行中にエラーが発生しました: {e}", file=sys.stderr)
        sys.exit(1)

    print(f"\n>>> 解析結果を {args.output} に書き出しました。")


if __name__ == "__main__":
    tolerate_unencodable_output()
    main()

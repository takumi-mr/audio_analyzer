#!/usr/bin/env python
"""手元の曲フォルダで、librosa による方式と学習済みモデルの方式を比べる評価コマンド。

1回目の実行: 全曲を解析し、正解データの下書き (labels.json) と要確認リストを作る
2回目以降  : labels.json で確認済みにした項目だけを正解として採点する
             (解析結果は保存してあるので、採点だけなら数秒で終わる)

音源は外部へ送信しない。出力フォルダのJSONにもファイル名と解析結果しか含まれない。
"""

import argparse
import gc
import json
import os
import random
import re
import sys
import time
import traceback
from pathlib import Path
from typing import Any

import numpy as np

from analyzer.beat_grid import shared_beats
from analyzer.filter.BandSplitterFilter import BandSplitterFilter
from analyzer.filter.CompressorFilter import CompressorFilter
from analyzer.filter.IAudioFilter import IAudioFilter
from analyzer.filter.SourceSeparatorFilter import (
    DEFAULT_SEPARATION_MODEL,
    SEPARATION_MODELS,
    SourceSeparatorFilter,
)
from analyzer.IAnalysisStrategy import IAnalysisStrategy
from analyzer.strategy.BeatThisStrategy import BeatThisStrategy
from analyzer.strategy.ChordEstimationStrategy import (
    DEFAULT_BASS_WEIGHT,
    ChordEstimationStrategy,
)
from analyzer.strategy.ChorusDetectionRepeatStrategy import (
    ChorusDetectionRepeatStrategy,
)
from analyzer.strategy.KeyDetectionStrategy import KeyDetectionStrategy
from analyzer.strategy.SimpleBeatStrategy import SimpleBeatStrategy
from analyzer.strategy.SKeyStrategy import SKeyStrategy
from benchmark import evaluate_chorus, evaluate_key, evaluate_tempo
from model.AudioSignal import AudioSignal
from reader.LibrosaAudioReader import LibrosaAudioReader
from writer.console import tolerate_unencodable_output

AUDIO_EXTENSIONS = {".wav", ".mp3", ".flac", ".ogg", ".m4a", ".aac"}
FIELDS = ("tempo_bpm", "key", "beats", "downbeats", "chorus")
CHORUS_LABELS = {"chorus"}

# ------------------------------------------------------------------ 採点


def evaluate_beats(
    truth: list[float], predicted: list[float], tolerance: float = 0.07
) -> float:
    """拍のF値 (%)。±70ms以内を1対1で対応づける、この分野の標準的な指標"""
    if not truth or not predicted:
        return 0.0
    a, b = sorted(truth), sorted(predicted)
    i = j = hits = 0
    while i < len(a) and j < len(b):
        if abs(a[i] - b[j]) <= tolerance:
            hits, i, j = hits + 1, i + 1, j + 1
        elif a[i] < b[j]:
            i += 1
        else:
            j += 1
    return round(200.0 * hits / (len(a) + len(b)), 1)


def score(field: str, truth: Any, predicted: Any) -> dict[str, float]:
    """1項目を採点する。値はすべて0〜100"""
    if predicted is None:
        predicted = 0.0 if field == "tempo_bpm" else "" if field == "key" else []
    if field == "tempo_bpm":
        result = evaluate_tempo(float(truth), float(predicted))
        return {
            "BPM ±4%": 100.0 * result["p_score_4"],
            "BPM 倍・半分を許容": 100.0 * result["octave_match"],
        }
    if field == "key":
        result = evaluate_key(truth, predicted)
        return {
            "キー完全一致": 100.0 * result["exact"],
            "キー MIREX": 100.0 * result["score"],
        }
    if field == "chorus":
        if not truth:  # サビのない曲と確認済み: 何も検出しなければ正解
            return {"サビ F1": 0.0 if predicted else 100.0}
        return {"サビ F1": evaluate_chorus(truth, predicted)["f1"]}
    label = "拍 F値" if field == "beats" else "小節頭 F値"
    return {label: evaluate_beats(truth, predicted)}


# ------------------------------------------------------------------ 解析


def _librosa_beats(signals: dict[str, AudioSignal]) -> list[float]:
    """librosa で求めた拍の時刻。SimpleBeatStrategy と同じ設定で求める"""
    import librosa

    parts = [signals[k] for k in ("target_drums", "target_bass") if k in signals]
    parts = parts or [signals["target"]]
    y = np.sum([p.data for p in parts], axis=0)
    sr = parts[0].sample_rate
    onset = librosa.onset.onset_strength(y=y, sr=sr)
    _, beats = librosa.beat.beat_track(
        onset_envelope=onset, sr=sr, start_bpm=100.0, units="time"
    )
    return [round(float(t), 3) for t in np.atleast_1d(beats)]


def _run(
    name: str,
    strategy: IAnalysisStrategy,
    signals: dict[str, AudioSignal],
    params: dict[str, Any],
    errors: dict[str, str],
    seconds: dict[str, float],
) -> dict[str, Any]:
    started = time.perf_counter()
    try:
        result = strategy.analyze(signals, dict(params))
        if result.get("status") == "error":
            errors[name] = str(result.get("message", "error"))
            result = {}
    except Exception as e:
        traceback.print_exc()
        errors[name] = f"{type(e).__name__}: {e}"
        result = {}
    seconds[name] = round(time.perf_counter() - started, 2)
    result.pop("status", None)
    return result


def analyze_song(
    signals: dict[str, AudioSignal],
    chord_engine: str = "hybrid",
    chord_bass_weight: float = DEFAULT_BASS_WEIGHT,
) -> dict[str, Any]:
    """1曲を各方式で解析する。返り値の variants は 方式名 -> 項目 -> 推定値"""
    errors: dict[str, str] = {}
    seconds: dict[str, float] = {}

    def run(name: str, strategy: IAnalysisStrategy, params: dict[str, Any]):
        return _run(name, strategy, signals, params, errors, seconds)

    def pipeline(
        tag: str, beat: dict[str, Any], with_key: bool = True
    ) -> dict[str, Any]:
        """拍の検出結果を引き継いで、コード・キー・サビを解析する"""
        chord = run(
            f"{tag}/chord",
            ChordEstimationStrategy(chord_engine, chord_bass_weight),
            beat,
        )
        context = {**beat, **chord}
        key = run(f"{tag}/key", KeyDetectionStrategy(), context) if with_key else {}
        chorus = run(
            f"{tag}/chorus", ChorusDetectionRepeatStrategy(), {**context, **key}
        )
        return {
            "key": key.get("estimated_key"),
            "chords": chord.get("chords"),
            "chorus": chorus.get("chorus_sections_repeat"),
        }

    beat = run("librosa/beat", SimpleBeatStrategy(), {})
    baseline = {"tempo_bpm": beat.get("tempo_bpm"), **pipeline("librosa", beat)}
    try:
        baseline["beats"] = _librosa_beats(signals)
    except Exception as e:
        errors["librosa/beats"] = str(e)
    variants: dict[str, dict[str, Any]] = {"librosa": baseline}

    neural = run("beat_this/beat", BeatThisStrategy(), {})
    if neural:
        variants["beat_this"] = {
            "tempo_bpm": neural.get("tempo_bpm"),
            "beats": neural.get("beat_times"),
            "downbeats": neural.get("downbeat_times"),
            "time_signature": neural.get("time_signature"),
        }
        if shared_beats(neural) is not None:
            variants["beat_this"].update(pipeline("beat_this", neural))
    skey = run("skey/key", SKeyStrategy(), {})
    if skey:
        variants["skey"] = {
            "key": skey["estimated_key"],
            "confidence": skey["key_confidence"],
        }
    return {"variants": variants, "errors": errors, "seconds": seconds}


def segments_to_chorus(segments: list[dict[str, Any]]) -> list[dict[str, float]]:
    """構造解析の区間からサビだけを取り出し、隣り合うものはまとめる"""
    merged: list[dict[str, float]] = []
    for segment in segments:
        if segment["label"] not in CHORUS_LABELS:
            continue
        start, end = round(segment["start"], 2), round(segment["end"], 2)
        if merged and start - merged[-1]["end_sec"] < 0.1:
            merged[-1]["end_sec"] = end
        else:
            merged.append({"start_sec": start, "end_sec": end})
    return merged


# ------------------------------------------------------------------ 下書き

# 下書きに採る優先順位。正しさの保証ではなく、確認の出発点として選ぶ
DRAFT_ORDER = {
    "tempo_bpm": ("beat_this", "librosa"),
    "key": ("skey", "beat_this", "librosa"),
    "beats": ("beat_this", "librosa"),
    "downbeats": ("beat_this",),
    "chorus": ("songformer", "beat_this", "librosa"),
}
NOTES = {
    "tempo_bpm": "テンポが方式によって違います",
    "key": "キーが方式によって違います",
    "beats": "拍の位置が方式によってずれています",
    "chorus": "サビの区間が方式によって違います",
}


def candidates(prediction: dict[str, Any], field: str) -> dict[str, Any]:
    return {
        name: values[field]
        for name, values in prediction["variants"].items()
        if values.get(field) is not None
    }


def find_disagreements(prediction: dict[str, Any]) -> list[str]:
    """方式どうしの答えが食い違う項目。先に人が確認すべき場所になる"""
    found = []
    for field, minimum in (
        ("tempo_bpm", 100.0),
        ("key", 100.0),
        ("beats", 80.0),
        ("chorus", 60.0),
    ):
        values = list(candidates(prediction, field).values())
        # 代表の指標 (score の先頭) で、最初の方式とほかの方式を比べる
        agreement = [
            next(iter(score(field, values[0], v).values())) if values[0] else 0.0
            for v in values[1:]
            if values[0] or v
        ]
        if agreement and min(agreement) < minimum:
            found.append(field)
    return found


def make_label(name: str, prediction: dict[str, Any]) -> dict[str, Any]:
    label: dict[str, Any] = {"title": Path(name).stem, "audio": name}
    for field in FIELDS:
        options = candidates(prediction, field)
        label[field] = next(
            (options[v] for v in DRAFT_ORDER[field] if v in options), None
        )
    label["verified"] = []
    return label


def update_labels(
    labels: list[dict[str, Any]], predictions: dict[str, dict[str, Any]]
) -> list[dict[str, Any]]:
    """人が確認した項目には触れず、未確認の項目だけを最新の下書きに置き換える"""
    existing = {label["audio"]: label for label in labels}
    updated = []
    for name, prediction in predictions.items():
        draft = make_label(name, prediction)
        old = existing.pop(name, None)
        if old is not None:
            kept = {f: old.get(f) for f in old.get("verified", [])}
            draft = {**old, **draft, **kept, "verified": old.get("verified", [])}
        draft["check_first"] = [
            f for f in find_disagreements(prediction) if f not in draft["verified"]
        ]
        updated.append(draft)
    return updated + list(existing.values())


# ------------------------------------------------------------------ 集計


def summarize(
    labels: list[dict[str, Any]], predictions: dict[str, dict[str, Any]]
) -> dict[str, Any]:
    """確認済みの項目だけで、方式ごとの平均点と曲別の点数を出す"""
    per_song: dict[str, Any] = {}
    collected: dict[str, dict[str, list[float]]] = {}
    for label in labels:
        prediction = predictions.get(label["audio"])
        if prediction is None:
            continue
        for field in label.get("verified", []):
            if field not in FIELDS or label.get(field) is None:
                continue
            for variant in prediction["variants"]:
                if not any(
                    field in p["variants"].get(variant, {})
                    for p in predictions.values()
                ):
                    continue  # この方式が扱わない項目
                value = prediction["variants"][variant].get(field)
                for metric, points in score(field, label[field], value).items():
                    collected.setdefault(metric, {}).setdefault(variant, []).append(
                        points
                    )
                    per_song.setdefault(label["audio"], {}).setdefault(metric, {})[
                        variant
                    ] = points
    metrics = {
        metric: {
            variant: {"mean": round(float(np.mean(v)), 1), "songs": len(v)}
            for variant, v in by_variant.items()
        }
        for metric, by_variant in collected.items()
    }
    return {"metrics": metrics, "per_song": per_song}


def render_report(
    labels: list[dict[str, Any]],
    predictions: dict[str, dict[str, Any]],
    summary: dict[str, Any],
) -> str:
    variants = list(
        dict.fromkeys(v for p in predictions.values() for v in p["variants"])
    )
    lines = [f"# 評価レポート ({len(predictions)} 曲)", ""]
    if summary["metrics"]:
        lines += ["## 点数 (確認済みの項目だけを採点、100点満点)", ""]
        lines += ["| 指標 | " + " | ".join(variants) + " |"]
        lines += ["|---" * (len(variants) + 1) + "|"]
        for metric, by_variant in summary["metrics"].items():
            cells = [
                f"{by_variant[v]['mean']} ({by_variant[v]['songs']}曲)"
                if v in by_variant
                else "-"
                for v in variants
            ]
            lines.append(f"| {metric} | " + " | ".join(cells) + " |")
        lines.append("")
    else:
        lines += [
            "まだ確認済みの正解がないため、点数は出していません。",
            '`labels.json` を直し、確かめた項目名を `"verified"` に書いて'
            "同じコマンドをもう一度実行すると採点します。",
            "",
        ]

    lines += ["## 先に確認したい項目 (方式どうしで答えが違うもの)", ""]
    by_name = {label["audio"]: label for label in labels}
    pending = 0
    for name, prediction in predictions.items():
        fields = by_name[name].get("check_first", [])
        if not fields:
            continue
        pending += 1
        lines.append(f"### {name}")
        for field in fields:
            options = candidates(prediction, field)
            if field in ("tempo_bpm", "key"):
                detail = " / ".join(f"{k}: {v}" for k, v in options.items())
            elif field == "chorus":
                detail = " / ".join(f"{k}: {_spans(v)}" for k, v in options.items())
            else:
                detail = " / ".join(f"{k}: {len(v)}拍" for k, v in options.items())
            lines.append(f"- {NOTES[field]} — {detail}")
        lines.append("")
    if not pending:
        lines += ["ありません。", ""]

    failed = [
        f"- {name}: {step} — {reason}"
        for name, p in predictions.items()
        for step, reason in p["errors"].items()
    ]
    if failed:
        lines += ["## 失敗した処理", "", *failed, ""]
    return "\n".join(lines)


def _spans(sections: list[dict[str, float]]) -> str:
    def clock(t: float) -> str:
        return f"{int(t) // 60}:{int(t) % 60:02d}"

    return (
        ", ".join(f"{clock(s['start_sec'])}-{clock(s['end_sec'])}" for s in sections)
        or "なし"
    )


# ------------------------------------------------------------------ 入出力


def load_json(path: Path, default: Any) -> Any:
    if not path.exists():
        return default
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def save_json(path: Path, data: Any) -> None:
    """途中で止めても壊れたファイルが残らないよう、書き終えてから置き換える"""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with open(temporary, "w", encoding="utf-8") as f:
        # 拍のような数値だけの配列は1行にまとめ、手で直しやすくする
        text = json.dumps(data, ensure_ascii=False, indent=2)
        f.write(
            re.sub(
                r"\[\s+(-?[\d.]+(?:,\s+-?[\d.]+)*)\s+\]",
                lambda m: "[" + re.sub(r"\s+", " ", m.group(1)) + "]",
                text,
            )
        )
    os.replace(temporary, path)


def write_clicks(
    signal: AudioSignal, beats: list[float], downbeats: list[float], path: Path
) -> None:
    """拍と小節頭を耳で確かめるため、原曲にクリック音 (小節頭は高い音) を重ねる"""
    import librosa
    import soundfile as sf

    sr, n = signal.sample_rate, len(signal.data)
    bars = np.asarray(downbeats, dtype=float)
    weak = [t for t in beats if not len(bars) or np.abs(bars - t).min() > 0.05]
    mix = 0.5 * signal.data
    for times, pitch in ((weak, 1000.0), (downbeats, 2000.0)):
        if len(times):
            mix = mix + 0.4 * librosa.clicks(
                times=np.asarray(times), sr=sr, length=n, click_freq=pitch
            )
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(path, np.clip(mix, -1, 1), sr)


def free_gpu() -> None:
    import torch

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def analyze_folder(
    folder: Path, songs: list[str], out: Path, args: argparse.Namespace
) -> dict[str, dict[str, Any]]:
    """未解析の曲だけを解析し、1曲ごとに保存する (途中で止めても続きから再開できる)"""
    store = out / "predictions.json"
    predictions: dict[str, dict[str, Any]] = {} if args.force else load_json(store, {})
    settings = {
        "separation": None if args.no_separation else args.separation_model,
        "chord_engine": args.chord_engine,
        "chord": "btc-ensemble-slash",
        # 既定値が変わっても、別の重みで解析した結果を再利用しないように記録する
        "chord_bass_weight": args.chord_bass_weight,
        # chord と chorus は、方式を変えたら名前も変え、解析し直す
        "chorus": "repeat-transposed",
    }

    def done(name: str) -> bool:
        # 失敗した処理がある曲は、環境を直したあとの再実行でやり直す
        previous = predictions.get(name, {})
        failed = set(previous.get("errors", {})) - {"songformer"}
        return previous.get("settings") == settings and not failed

    todo = [s for s in songs if not done(s)]

    reader = LibrosaAudioReader()
    filters: list[IAudioFilter] = []
    if not args.no_separation and todo:
        filters.append(SourceSeparatorFilter(model_name=args.separation_model))
    filters += [
        BandSplitterFilter(target_key="target_drums", cutoff_hz=150.0),
        CompressorFilter(target_key="target_drums_low", threshold=0.2, ratio=3.0),
    ]
    for i, name in enumerate(todo, 1):
        print(f"\n===== [{i}/{len(todo)}] {name} =====")
        started = time.perf_counter()
        try:
            random.seed(0)  # Demucsは乱数で位置をずらすため、固定しないと点数が揺れる
            signals = {"target": reader.read(str(folder / name))}
            original = signals["target"]
            for audio_filter in filters:
                signals = audio_filter.apply(signals)
            free_gpu()
            prediction = analyze_song(
                signals, args.chord_engine, args.chord_bass_weight
            )
            grid = prediction["variants"].get("beat_this", {})
            if not args.no_clicks and grid.get("beats"):
                write_clicks(
                    original,
                    grid["beats"],
                    grid.get("downbeats") or [],
                    (out / "clicks" / name).with_suffix(".wav"),
                )
        except Exception as e:
            traceback.print_exc()
            reason = f"{type(e).__name__}: {e}"
            prediction = {"variants": {}, "errors": {"read": reason}, "seconds": {}}
        prediction["settings"] = settings
        prediction["total_seconds"] = round(time.perf_counter() - started, 1)
        predictions[name] = prediction
        save_json(store, predictions)
        free_gpu()

    if args.songformer:
        add_songformer(folder, songs, predictions)
        save_json(store, predictions)
    return {name: predictions[name] for name in songs}


def add_songformer(
    folder: Path, songs: list[str], predictions: dict[str, dict[str, Any]]
) -> None:
    import librosa

    from model.songformer.runner import SAMPLE_RATE, run_songformer

    def loader(name: str):
        def load() -> np.ndarray:
            signal = LibrosaAudioReader().read(str(folder / name))
            return librosa.resample(
                signal.data, orig_sr=signal.sample_rate, target_sr=SAMPLE_RATE
            )

        return load

    todo = [
        s
        for s in songs
        if "songformer" not in predictions[s]["variants"]
        and "read" not in predictions[s]["errors"]
    ]
    if not todo:
        return
    # 他のモデルが使っていたVRAMを空けてから、別プロセスで全曲まとめて処理する
    from analyzer.strategy.BeatThisStrategy import _load_tracker

    _load_tracker.cache_clear()
    free_gpu()
    print(f"\n===== SongFormer ({len(todo)} 曲) =====")
    try:
        results = run_songformer({name: loader(name) for name in todo})
    except Exception as e:
        traceback.print_exc()
        results = {name: {"error": f"{type(e).__name__}: {e}"} for name in todo}
    for name, result in results.items():
        predictions[name]["errors"].pop("songformer", None)
        if "error" in result:
            predictions[name]["errors"]["songformer"] = result["error"]
        else:
            predictions[name]["variants"]["songformer"] = {
                "chorus": segments_to_chorus(result["segments"]),
                "segments": result["segments"],
            }


def main(cli_args: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="曲フォルダで新旧の解析方式を比べ、正解データの下書きを作る"
    )
    parser.add_argument("folder", help="曲の入ったフォルダ (サブフォルダも対象)")
    parser.add_argument(
        "-o", "--output", default="eval_out", help="出力フォルダ (既定: eval_out)"
    )
    parser.add_argument(
        "--songformer",
        action="store_true",
        help="サビ検出の比較に SongFormer も加える (重み約2.8GB、非商用ライセンス)",
    )
    parser.add_argument(
        "--no-separation", action="store_true", help="Demucsによる音源分離を省く"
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
    parser.add_argument("--chord-bass-weight", type=float, default=DEFAULT_BASS_WEIGHT)
    parser.add_argument(
        "--no-clicks", action="store_true", help="拍の確認用音声を書き出さない"
    )
    parser.add_argument("--force", action="store_true", help="全曲を解析し直す")
    args = parser.parse_args(cli_args)

    folder, out = Path(args.folder), Path(args.output)
    if not folder.is_dir():
        parser.error(f"フォルダが見つかりません: {folder}")
    songs = sorted(
        p.relative_to(folder).as_posix()
        for p in folder.rglob("*")
        if p.suffix.lower() in AUDIO_EXTENSIONS
        and not p.resolve().is_relative_to(out.resolve())
    )
    if not songs:
        parser.error(f"音声ファイルがありません: {folder}")

    import torch

    print(
        f"使用デバイス: {torch.cuda.get_device_name(0)}"
        if torch.cuda.is_available()
        else "使用デバイス: CPU (GPUを使うには CUDA 版の PyTorch が必要です)"
    )
    try:  # 手で直したJSONの書き間違いは、長い解析を始める前に知らせる
        labels = load_json(out / "labels.json", [])
    except json.JSONDecodeError as e:
        print(f"Error: labels.json を読めません: {e}", file=sys.stderr)
        sys.exit(1)

    predictions = analyze_folder(folder, songs, out, args)
    labels = update_labels(labels, predictions)
    save_json(out / "labels.json", labels)
    summary = summarize(labels, predictions)
    save_json(out / "summary.json", summary)
    report = render_report(labels, predictions, summary)
    (out / "report.md").write_text(report, encoding="utf-8")
    print("\n" + report)
    print(f"\n>>> {out}/report.md と {out}/labels.json に書き出しました。")


if __name__ == "__main__":
    tolerate_unencodable_output()
    main()

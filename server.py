import json
import os
import re
import shutil
import threading
import uuid
from contextlib import asynccontextmanager
from typing import Any, Literal

import soundfile as sf
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

# コア解析コンポーネントのインポート
from analyzer.AudioAnalyzer import AudioAnalyzer
from analyzer.filter.BandSplitterFilter import BandSplitterFilter
from analyzer.filter.CompressorFilter import CompressorFilter
from analyzer.filter.FastStemFilter import FastStemFilter
from analyzer.filter.HermonicSeparationFilter import HarmonicSeparationFilter
from analyzer.filter.IAudioFilter import IAudioFilter
from analyzer.filter.SourceSeparatorFilter import (
    DEFAULT_SEPARATION_MODEL,
    SourceSeparatorFilter,
)
from analyzer.filter.StemExportFilter import StemExportFilter, write_stems
from analyzer.IAnalysisStrategy import IAnalysisStrategy
from analyzer.strategy.BeatThisStrategy import BeatThisStrategy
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
from analyzer.strategy.ChorusDetectionSSMStrategy import ChorusDetectionSSMStrategy
from analyzer.strategy.ChorusDetectionStrategy import ChorusDetectionStrategy
from analyzer.strategy.ChorusDetectionVocalStrategy import ChorusDetectionVocalStrategy
from analyzer.strategy.GenreClassificationStrategy import GenreClassificationStrategy
from analyzer.strategy.KeyDetectionStrategy import KeyDetectionStrategy
from analyzer.strategy.ParallelStrategy import ParallelStrategy
from analyzer.strategy.SimpleBeatStrategy import SimpleBeatStrategy
from analyzer.strategy.SKeyStrategy import SKeyStrategy
from effect.GenreTransformer import GenreTransformer
from effect.presets import PRESETS
from reader.LibrosaAudioReader import LibrosaAudioReader
from writer.IResultWriter import IResultWriter

UPLOAD_DIR = os.path.abspath("temp_uploads")
# frontend/ で npm run build した結果。Git には含まれない
FRONTEND_DIR = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "frontend", "dist"
)
os.makedirs(UPLOAD_DIR, exist_ok=True)


# lifespan ハンドラでスタートアップのクリーンアップ処理
@asynccontextmanager
async def lifespan(app: FastAPI):
    if os.path.exists(UPLOAD_DIR):
        try:
            shutil.rmtree(UPLOAD_DIR)
        except Exception as e:
            print(f"[Warning] Failed to clean up upload dir on startup: {e}")
    os.makedirs(UPLOAD_DIR, exist_ok=True)
    yield


app = FastAPI(title="Audio Analyzer API Server", lifespan=lifespan)

# CORSの許可
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
# ビルド前でも API は使えるよう、フォルダの有無は確かめない
app.mount(
    "/assets",
    StaticFiles(directory=os.path.join(FRONTEND_DIR, "assets"), check_dir=False),
    name="assets",
)


class InMemoryResultWriter(IResultWriter):
    """process_multi の結果をメモリ上で受け取るためのライター"""

    def __init__(self):
        self.result: dict[str, Any] = {"status": "success"}

    def write(self, filepath: str, result: dict[str, Any]) -> None:
        self.result.update(result)


@app.get("/", response_class=HTMLResponse)
def read_index():
    index_path = os.path.join(FRONTEND_DIR, "index.html")
    if not os.path.exists(index_path):
        return HTMLResponse(
            '<meta charset="UTF-8"><p>画面がまだビルドされていません。frontend フォルダで '
            "<code>npm ci</code> と <code>npm run build</code> を実行してから、"
            "このページを開き直してください。</p>",
            status_code=503,
        )
    # ビルドし直したら必ず新しい画面になるよう、毎回サーバーに確認させる
    return FileResponse(index_path, headers={"Cache-Control": "no-cache"})


# ---------------------------------------------------------------- トラック保存領域
# temp_uploads/<track_id>/analysis.json
# temp_uploads/<track_id>/<variant>/<stem>.flac   variant は original または dance-100 等

_NAME = re.compile(r"[A-Za-z0-9-]+")
_render_lock = threading.Lock()


def _track_dir(track_id: str) -> str:
    # URL由来の値をパスに使うため、区切り文字を含む名前は受け付けない
    if not _NAME.fullmatch(track_id):
        raise HTTPException(status_code=404, detail="Track not found")
    return os.path.join(UPLOAD_DIR, track_id)


def _variant_dir(track_id: str, variant: str) -> str:
    if not _NAME.fullmatch(variant):
        raise HTTPException(status_code=404, detail="Variant not found")
    return os.path.join(_track_dir(track_id), variant)


def _analysis_path(track_id: str) -> str:
    os.makedirs(_track_dir(track_id), exist_ok=True)
    return os.path.join(_track_dir(track_id), "analysis.json")


def _stem_urls(track_id: str, variant: str, names: list[str]) -> dict[str, str]:
    return {n: f"/api/tracks/{track_id}/{variant}/{n}.flac" for n in names}


class RemixRequest(BaseModel):
    genre: str
    intensity: float = Field(default=1.0, ge=0.0, le=1.0)


@app.get("/api/genres")
def list_genre_presets() -> list[dict[str, Any]]:
    return [
        {
            "id": p.id,
            "label": p.label,
            "description": p.description,
            "target_bpm": p.target_bpm,
        }
        for p in PRESETS.values()
    ]


@app.post("/api/tracks/{track_id}/remix")
def remix_track(track_id: str, request: RemixRequest) -> dict[str, Any]:
    """解析済みトラックを別ジャンル風に変換し、ステムのURLを返す"""
    if request.genre not in PRESETS:
        raise HTTPException(status_code=400, detail=f"Unknown genre: {request.genre}")
    source_dir = _variant_dir(track_id, "original")
    if not os.path.isdir(source_dir):
        raise HTTPException(status_code=404, detail="Track not found")

    variant = f"{request.genre}-{round(request.intensity * 100)}"
    out_dir = _variant_dir(track_id, variant)
    meta_path = os.path.join(out_dir, "remix.json")

    # 変換はメモリとCPUを多く使うため同時に1件だけ実行する
    with _render_lock:
        if not os.path.exists(meta_path):
            with open(
                os.path.join(_track_dir(track_id), "analysis.json"), encoding="utf-8"
            ) as f:
                analysis = json.load(f)
            stems, sample_rate = {}, 44100
            for name in analysis["stems"]:
                data, sample_rate = sf.read(
                    os.path.join(source_dir, f"{name}.flac"), dtype="float32"
                )
                stems[name] = data.T
            try:
                result = GenreTransformer().transform(
                    stems,
                    sample_rate,
                    request.genre,
                    chords=analysis.get("chords"),
                    chorus_sections=analysis.get("chorus_sections_repeat"),
                    tempo_bpm=analysis.get("tempo_bpm"),
                    intensity=request.intensity,
                    beat_times=analysis.get("beat_times"),
                    downbeat_times=analysis.get("downbeat_times"),
                )
            except Exception as e:
                import traceback

                traceback.print_exc()
                raise HTTPException(status_code=500, detail=f"Remix error: {e}") from e
            write_stems(result.stems, sample_rate, out_dir)
            # 完了の印を兼ねるため、ステムを書き終えてから保存する
            with open(meta_path, "w", encoding="utf-8") as f:
                json.dump(
                    {
                        "variant": variant,
                        "genre": request.genre,
                        "label": PRESETS[request.genre].label,
                        "tempo_bpm": result.tempo_bpm,
                        "time_ratio": result.time_ratio,
                        "stems": _stem_urls(track_id, variant, list(result.stems)),
                    },
                    f,
                    ensure_ascii=False,
                )
    with open(meta_path, encoding="utf-8") as f:
        return json.load(f)


@app.get("/api/tracks/{track_id}/{variant}/{stem}.flac")
def get_stem(track_id: str, variant: str, stem: str):
    if not _NAME.fullmatch(stem):
        raise HTTPException(status_code=404, detail="Stem not found")
    path = os.path.join(_variant_dir(track_id, variant), f"{stem}.flac")
    if not os.path.exists(path):
        raise HTTPException(status_code=404, detail="Stem not found")
    return FileResponse(path, media_type="audio/flac")


class AnalysisProgress:
    """解析の進み具合。工程ごとの重みは、RTX 3070 で5分の曲を解析したときのおよその秒数"""

    def __init__(self) -> None:
        self.label = "準備中"
        self.fraction = 0.0
        self._stages: list[tuple[object, str, float]] = []
        self._current = -1

    def plan(self, stages: list[tuple[object, str, float]]) -> None:
        self._stages = stages

    def start(self, step: object) -> None:
        for i, (stage, label, _) in enumerate(self._stages):
            if stage is step:
                self._current, self.label = i, label
                self.advance(0.0)

    def advance(self, done: float) -> None:
        """今の工程がどこまで進んだか (0〜1) を、全体の割合に直す"""
        weights = [weight for _, _, weight in self._stages]
        finished = sum(weights[: self._current]) + weights[self._current] * done
        self.fraction = finished / sum(weights)


_progress: dict[str, AnalysisProgress] = {}


@app.get("/api/progress/{job_id}")
def get_progress(job_id: str) -> dict[str, Any]:
    """/api/analyze に渡した job_id の進み具合を返す。終わった解析は 404 になる"""
    progress = _progress.get(job_id)
    if progress is None:
        raise HTTPException(status_code=404, detail="Job not found")
    return {"label": progress.label, "fraction": round(progress.fraction, 3)}


@app.post("/api/analyze")
def analyze_audio(
    file: UploadFile = File(...),
    chord_engine: str | None = "hybrid",
    separation: Literal["demucs", "fast"] = "demucs",
    separation_model: Literal[
        "htdemucs", "htdemucs_ft", "htdemucs_6s", "scnet_xl"
    ] = DEFAULT_SEPARATION_MODEL,
    beat_engine: Literal["librosa", "beat_this"] = "beat_this",
    key_engine: Literal["rules", "skey"] = "rules",
    chord_bass_weight: float = DEFAULT_BASS_WEIGHT,
    job_id: str | None = Query(None, pattern=r"^[A-Za-z0-9-]{1,64}$"),
):
    filename = file.filename or "uploaded_file"
    # 1. サポートフォーマットの検証
    ext = os.path.splitext(filename)[1].lower()
    if ext not in [".wav", ".mp3", ".flac", ".ogg", ".m4a"]:
        raise HTTPException(status_code=400, detail=f"Unsupported file format: {ext}")

    # 2. 一時保存用のファイルを作成
    track_id = str(uuid.uuid4())
    unique_filename = f"{track_id}{ext}"
    temp_path = os.path.join(UPLOAD_DIR, unique_filename)

    try:
        with open(temp_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
    except Exception as e:
        raise HTTPException(
            status_code=500, detail=f"Failed to save temporary upload: {e}"
        ) from e

    # 3. AudioAnalyzerでフル解析を一括実行 (読込・Demucs分離は1回のみ)
    progress = AnalysisProgress()
    if job_id:
        _progress[job_id] = progress
    try:
        reader = LibrosaAudioReader()
        mem_writer = InMemoryResultWriter()

        # 音源分離およびドラムアタック強調前処理フィルター
        stem_export = StemExportFilter(_variant_dir(track_id, "original"))
        separator = (
            FastStemFilter()
            if separation == "fast"
            else SourceSeparatorFilter(
                model_name=separation_model, on_progress=progress.advance
            )
        )
        filters: list[IAudioFilter] = [
            separator,
            stem_export,
            BandSplitterFilter(target_key="target_drums", cutoff_hz=150.0),
            CompressorFilter(target_key="target_drums_low", threshold=0.2, ratio=3.0),
            HarmonicSeparationFilter(),
        ]

        analyzer = AudioAnalyzer(
            reader, mem_writer, SimpleBeatStrategy(), filters=filters
        )

        input_paths = {"target": temp_path}

        # 全ての解析戦略を一括実行 (process_multi で読込・分離が1回のみ)
        beat = (
            BeatThisStrategy(fallback=SimpleBeatStrategy())
            if beat_engine == "beat_this"
            else SimpleBeatStrategy()
        )
        chord = ChordEstimationStrategy(
            engine=chord_engine or "hybrid", bass_weight=chord_bass_weight
        )
        key = SKeyStrategy() if key_engine == "skey" else KeyDetectionStrategy()
        # サビ検出は5手法を同時に実行し、比較できるようにする
        chorus = ParallelStrategy(
            [
                ChorusDetectionStrategy(),  # 手法A: RMS + スペクトル重心
                ChorusDetectionVocalStrategy(),  # 手法B: ボーカル分離 + 適応閾値
                ChorusDetectionSSMStrategy(),  # 手法C: 自己類似行列(SSM)構造解析
                ChorusDetectionBeatSSMStrategy(),  # 手法D: ビート同期SSM + 対角パス強調
                ChorusDetectionRepeatStrategy(),  # 手法E: 繰り返される区間の組 (既定)
            ]
        )
        genre = GenreClassificationStrategy()
        strategies: list[IAnalysisStrategy] = [beat, chord, key, chorus, genre]

        separation_weight = {"htdemucs_ft": 30, "scnet_xl": 24}.get(
            separation_model, 10
        )
        progress.plan(
            [
                (reader, "曲を読み込み中", 1),
                (separator, "音源を分離中", separation_weight),
                (stem_export, "ステムを保存中", 2),
                (beat, "拍を検出中", 2),
                (chord, "コードを推定中", 11),
                (key, "キーを推定中", 5),
                (chorus, "サビを検出中", 10),
                (genre, "ジャンルを判定中", 8),
            ]
        )
        analyzer.process_multi(
            input_paths, strategies, "dummy_path", on_step=progress.start
        )

        result_data = dict(mem_writer.result)
        result_data["audio_url"] = f"/api/audio/{unique_filename}"
        result_data["filename"] = filename
        result_data["track_id"] = track_id
        result_data["stems"] = _stem_urls(track_id, "original", stem_export.stem_names)
        with open(_analysis_path(track_id), "w", encoding="utf-8") as f:
            json.dump(result_data, f, ensure_ascii=False)

        return result_data

    except Exception as e:
        import traceback

        traceback.print_exc()
        if os.path.exists(temp_path):
            try:
                os.remove(temp_path)
            except Exception:
                pass
        shutil.rmtree(_track_dir(track_id), ignore_errors=True)
        raise HTTPException(
            status_code=500, detail=f"Analysis pipeline error: {e!s}"
        ) from e
    finally:
        if job_id:
            _progress.pop(job_id, None)


@app.get("/api/audio/{filename}")
def get_audio_stream(filename: str):
    file_path = os.path.join(UPLOAD_DIR, filename)
    if not os.path.exists(file_path):
        raise HTTPException(status_code=404, detail="Audio file not found")
    return FileResponse(file_path, media_type="audio/mpeg")


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("server:app", host="127.0.0.1", port=8000, reload=True)

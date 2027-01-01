"""SongFormer (楽曲構造解析) を別プロセスで呼び出す。評価での比較専用。

重みの配布元: https://huggingface.co/ASLP-lab/SongFormer
同梱されている MuQ の重みは CC-BY-NC 4.0 (非商用) のため、標準の解析には組み込んでいない。
"""

import json
import os
import subprocess
import sys
import tempfile
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

SAMPLE_RATE = 24000
REPO_ID = "ASLP-lab/SongFormer"
# 配布元のPythonコードを実行するため、内容を確認した版に固定する
REVISION = "a75880ed1b7375ac71860ec6c4fc9c899cf99515"


def run_songformer(
    loaders: dict[str, Callable[[], np.ndarray]], model_dir: str | None = None
) -> dict[str, dict[str, Any]]:
    """
    曲名 -> 24kHzモノラル波形を返す関数、を受け取り、曲名 -> 結果を返す。
    結果は {"segments": [{"label", "start", "end"}]} または {"error": 理由}。
    """
    import torch
    from huggingface_hub import snapshot_download

    if model_dir is None:
        model_dir = snapshot_download(
            REPO_ID,
            revision=REVISION,
            ignore_patterns=["SongFormer.pt", "SongFormer.safetensors", "*.png"],
        )

    results: dict[str, dict[str, Any]] = {}
    with tempfile.TemporaryDirectory() as tmp:
        jobs = {}
        for i, (name, load) in enumerate(loaders.items()):
            path = os.path.join(tmp, f"{i}.npy")
            np.save(path, load().astype(np.float32))
            jobs[name] = {"input": path, "output": os.path.join(tmp, f"{i}.json")}

        def launch(device: str, names: list[str]) -> None:
            job_path = os.path.join(tmp, "jobs.json")
            with open(job_path, "w", encoding="utf-8") as f:
                json.dump({"device": device, "jobs": [jobs[n] for n in names]}, f)
            worker = Path(__file__).with_name("worker.py")
            done = subprocess.run(
                [sys.executable, str(worker), str(model_dir), job_path],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
                text=True,
                encoding="utf-8",
                errors="replace",
            )
            for name in names:
                if os.path.exists(jobs[name]["output"]):
                    with open(jobs[name]["output"], encoding="utf-8") as f:
                        results[name] = json.load(f)
                else:
                    tail = (done.stderr or "").strip().splitlines()[-1:]
                    results[name] = {"error": " ".join(tail) or "異常終了しました"}

        device = "cuda" if torch.cuda.is_available() else "cpu"
        launch(device, list(loaders))
        oom = [n for n, r in results.items() if "OutOfMemory" in r.get("error", "")]
        if oom:
            print(f"[SongFormer] VRAM不足の {len(oom)} 曲をCPUで再実行します...")
            for name in oom:
                os.remove(jobs[name]["output"])
            launch("cpu", oom)
    return results

"""SongFormer を独立プロセスで実行するワーカー。

SongFormer のコードは `model` や `dataset` という名前のトップレベルモジュールを使い、
本リポジトリの `model/` と衝突するため、必ず別プロセスで起動する (runner.py 参照)。
プロセスが終わればVRAMも確実に解放される。

usage: python worker.py <モデルのディレクトリ> <ジョブJSON>
ジョブJSON: {"device": "cuda", "jobs": [{"input": "a.npy", "output": "a.json"}]}
input は 24kHz モノラルの float32 波形。
"""

import json
import os
import sys
import types

SAMPLE_RATE = 24000


def collect_hidden_states(encoder):
    """transformers 5 のエンコーダは中間層の出力を返さなくなったため、フックで集めて補う。"""
    states = []
    for layer in encoder.layers:
        layer.register_forward_pre_hook(
            lambda _m, args, kwargs: states.append(
                args[0] if args else kwargs["hidden_states"]
            ),
            with_kwargs=True,
        )
    original = encoder.forward

    def forward(hidden_states, attention_mask=None, **_kwargs):
        states.clear()
        last = original(hidden_states, attention_mask=attention_mask)[0]
        collected = (*states, last)
        states.clear()
        return {"hidden_states": collected, "last_hidden_state": last}

    encoder.forward = forward


def reduce_precision(model, device):
    """重いエンコーダ部分だけ半精度で計算し、VRAM 8GBに収まりやすくする。"""
    import torch

    dtype = torch.float16 if device == "cuda" else torch.bfloat16

    def wrap(fn):
        def run(*args, **kwargs):
            with torch.autocast(device, dtype=dtype):
                return fn(*args, **kwargs)

        return run

    model.muq.model.encoder = wrap(model.muq.model.encoder)
    model.musicfm.encoder = wrap(model.musicfm.encoder)
    infer = model.songformer.infer

    def infer_full_precision(input_embeddings, **kwargs):
        return infer(input_embeddings=input_embeddings.float(), **kwargs)

    model.songformer.infer = infer_full_precision


def main(model_dir: str, job_path: str) -> None:
    os.environ["SONGFORMER_LOCAL_DIR"] = model_dir
    sys.path.insert(0, model_dir)
    # msaf は学習時の評価でしか使われないのに依存が重く新しいPythonで入らないため、空の代役を置く
    msaf_eval = types.ModuleType("msaf.eval")
    msaf_eval.compute_results = None  # type: ignore[attr-defined]
    sys.modules["msaf"] = types.ModuleType("msaf")
    sys.modules["msaf.eval"] = msaf_eval

    import muq.muq.models.muq_model as muq_model  # type: ignore
    import numpy as np
    import torch
    from configuration_songformer import SongFormerConfig  # type: ignore
    from modeling_songformer import SongFormerModel  # type: ignore
    from omegaconf import OmegaConf  # type: ignore
    from safetensors.torch import load_file
    from transformers import Wav2Vec2ConformerConfig

    # MuQ は設定を素の辞書で渡すが、transformers 5 は正規の Config を要求する
    def to_config(raw):
        plain = OmegaConf.to_container(raw) if OmegaConf.is_config(raw) else dict(raw)
        config = Wav2Vec2ConformerConfig(**plain)
        config._attn_implementation = "sdpa"  # 素朴な実装だと420秒窓で約7GB以上使う
        return config

    muq_model.EasyDict = to_config

    with open(job_path, encoding="utf-8") as f:
        request = json.load(f)
    device = request["device"]
    torch.manual_seed(0)

    model = SongFormerModel(SongFormerConfig())
    model.load_state_dict(load_file(os.path.join(model_dir, "model.safetensors")))
    model.to(device).eval()
    for encoder in (model.muq.model.conformer, model.musicfm.conformer):
        encoder.config._attn_implementation = "sdpa"
        collect_hidden_states(encoder)

    if device == "cuda" or os.environ.get("SONGFORMER_AUTOCAST"):
        reduce_precision(model, device)

    for job in request["jobs"]:
        audio = np.load(job["input"])
        # 420秒窓や30秒窓の端数がごく短いと本家コードが無限ループや欠落を起こすため切り落とす
        if len(audio) % (30 * SAMPLE_RATE) <= 1024:
            audio = audio[: len(audio) // (30 * SAMPLE_RATE) * (30 * SAMPLE_RATE)]
        try:
            with torch.inference_mode():
                result = {"segments": model(audio)}
        except Exception as e:  # 1曲の失敗 (VRAM不足など) で残りの曲を止めない
            result = {"error": f"{type(e).__name__}: {e}"}
            if device == "cuda":
                torch.cuda.empty_cache()
        with open(job["output"], "w", encoding="utf-8") as f:
            json.dump(result, f)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])

"""Stage 0 — M6 ベンチマーク（プロトコル §13）

各モデルについて、固定プロンプト（短・長）× 反復回数 を temperature=0 で実行し、
prefill/生成速度、TTFT、ピークメモリ、swap、所要時間、熱状態を記録する。

使い方:
    uv run python -m felai.benchmark.stage0 --config configs/stage0.yaml
"""
import argparse
import json
import os
import time
import uuid

import mlx.core as mx
import psutil
import yaml
from huggingface_hub import snapshot_download
from mlx_lm import load, stream_generate
from mlx_lm.sample_utils import make_sampler

from felai.runlog.meta import base_meta, prompt_hash, swap_used_mb, thermal_state

# 長さ調整用の固定本文（内容は性能測定にのみ使う）
FILLER = (
    "In a synthetic world, objects have colors, shapes, and materials. "
    "A rule maps an attribute combination to an outcome. Observers record episodes "
    "that describe which objects were combined and what happened. "
)


def build_prompt(tokenizer, target_tokens):
    body = ""
    while len(tokenizer.encode(body)) < target_tokens:
        body += FILLER
    msg = [{"role": "user", "content": body + "\n\nSummarize the rules implied above in detail."}]
    kwargs = {"add_generation_prompt": True, "tokenize": False}
    try:
        return tokenizer.apply_chat_template(msg, enable_thinking=False, **kwargs)
    except TypeError:
        return tokenizer.apply_chat_template(msg, **kwargs)


def one_run(model, tokenizer, prompt, max_tokens):
    sampler = make_sampler(temp=0.0)
    mx.reset_peak_memory()
    proc = psutil.Process()
    swap0 = swap_used_mb()
    rss_peak = proc.memory_info().rss
    t0 = time.perf_counter()
    ttft = None
    last = None
    text = []
    for resp in stream_generate(model, tokenizer, prompt, max_tokens=max_tokens, sampler=sampler):
        if ttft is None:
            ttft = time.perf_counter() - t0
        text.append(resp.text)
        last = resp
        rss_peak = max(rss_peak, proc.memory_info().rss)
    wall = time.perf_counter() - t0
    return {
        "prompt_tokens": last.prompt_tokens,
        "output_tokens": last.generation_tokens,
        "prefill_tok_s": round(last.prompt_tps, 2),
        "generation_tok_s": round(last.generation_tps, 2),
        "ttft_s": round(ttft, 3),
        "wall_s": round(wall, 3),
        "mlx_peak_memory_GB": round(mx.get_peak_memory() / 1e9, 3),
        "process_rss_peak_GB": round(rss_peak / 1e9, 3),
        "swap_before_MB": swap0,
        "swap_after_MB": swap_used_mb(),
        "thermal_state": thermal_state(),
        "output_hash": prompt_hash("".join(text)),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/stage0.yaml")
    a = ap.parse_args()
    cfg = yaml.safe_load(open(a.config))
    out_dir = os.path.join("runs", "stage0")
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, f"stage0_{time.strftime('%Y%m%d_%H%M%S')}.jsonl")

    for m in cfg["models"]:
        path = snapshot_download(m["repo"], revision=m.get("revision"))
        revision = os.path.basename(path)
        t_load = time.perf_counter()
        model, tokenizer = load(path)
        load_s = time.perf_counter() - t_load
        print(f"== {m['repo']} @ {revision[:10]}  load {load_s:.1f}s", flush=True)
        # ウォームアップ（記録しない）
        one_run(model, tokenizer, build_prompt(tokenizer, 128), 16)
        for plen in cfg["prompt_tokens"]:
            prompt = build_prompt(tokenizer, plen)
            for rep in range(cfg["repeats"]):
                r = one_run(model, tokenizer, prompt, cfg["max_output_tokens"])
                row = {
                    "run_id": str(uuid.uuid4()), **base_meta(),
                    "model": m["name"], "model_repo": m["repo"], "model_revision": revision,
                    "quantization": m["quantization"], "load_s": round(load_s, 2),
                    "target_prompt_tokens": plen, "repeat": rep, "temperature": 0.0,
                    "prompt_hash": prompt_hash(prompt), **r,
                }
                with open(out_path, "a") as f:
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")
                print(f"  prompt={r['prompt_tokens']:>5} rep={rep} prefill={r['prefill_tok_s']:>8} tok/s "
                      f"gen={r['generation_tok_s']:>6} tok/s ttft={r['ttft_s']}s peak={r['mlx_peak_memory_GB']}GB "
                      f"swapΔ={(r['swap_after_MB'] or 0) - (r['swap_before_MB'] or 0):.0f}MB", flush=True)
        del model, tokenizer
        mx.clear_cache()
    print(f"saved: {out_path}")


if __name__ == "__main__":
    main()

"""L_canon（ground truth 規則の正準表現のトークン長, プロトコル §6）を測る。

使い方:
    uv run python -m felai.tasks.measure_lcanon --repo mlx-community/Qwen3.5-9B-4bit --seeds 200
"""
import argparse
from pathlib import Path
import json
import statistics as st

from huggingface_hub import snapshot_download
from mlx_lm.tokenizer_utils import load as load_tokenizer

from felai.tasks.alchemy import TASK_GENERATOR_VERSION, build_chain

RATIOS = [0.25, 0.5, 1, 2, 4]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default="mlx-community/Qwen3.5-9B-4bit")
    ap.add_argument("--seeds", type=int, default=200)
    a = ap.parse_args()
    path = snapshot_download(a.repo)
    tok = load_tokenizer(Path(path))
    lc, exp_tokens = [], []
    for s in range(a.seeds):
        w, ex, _ = build_chain(s)
        lc.append(len(tok.encode(w.canonical_text())))
        exp_tokens.append([len(tok.encode("\n".join(e["text"] for e in g))) for g in ex])
    L = st.median(lc)
    out = {
        "task_generator_version": TASK_GENERATOR_VERSION,
        "tokenizer_repo": a.repo,
        "seeds": a.seeds,
        "L_canon_median": L, "L_canon_min": min(lc), "L_canon_max": max(lc),
        "raw_experience_tokens_per_gen_median": [st.median(e[g] for e in exp_tokens) for g in range(3)],
        "B_transfer_candidates": {str(r): round(r * L) for r in RATIOS},
    }
    print(json.dumps(out, ensure_ascii=False, indent=1))
    with open("results/l_canon.json", "w") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()

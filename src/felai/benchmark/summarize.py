"""Stage 0 の jsonl を集計し results/stage0_summary.csv を出力する。

使い方: uv run python -m felai.benchmark.summarize runs/stage0/stage0_*.jsonl
"""
import sys

import pandas as pd


def main():
    df = pd.concat(pd.read_json(p, lines=True) for p in sys.argv[1:])
    g = df.groupby(["model", "target_prompt_tokens"])
    out = g.agg(
        n=("run_id", "count"),
        prompt_tokens=("prompt_tokens", "first"),
        output_tokens=("output_tokens", "mean"),
        prefill_tok_s=("prefill_tok_s", "mean"),
        prefill_sd=("prefill_tok_s", "std"),
        generation_tok_s=("generation_tok_s", "mean"),
        generation_sd=("generation_tok_s", "std"),
        ttft_s=("ttft_s", "mean"),
        wall_s=("wall_s", "mean"),
        mlx_peak_GB=("mlx_peak_memory_GB", "max"),
        swap_delta_MB=("swap_after_MB", lambda s: 0),
        distinct_outputs=("output_hash", "nunique"),
        thermal=("thermal_state", lambda s: ",".join(sorted(set(map(str, s))))),
    ).round(3)
    out["swap_delta_MB"] = (g["swap_after_MB"].max() - g["swap_before_MB"].min()).round(1)
    # q_self の予備値: 同一条件の反復で出力が一致しなかった割合（1 - 1/distinct は近似）
    out["q_self_prelim"] = (out["distinct_outputs"] > 1).astype(int)
    out.to_csv("results/stage0_summary.csv")
    print(out.to_string())


if __name__ == "__main__":
    main()

"""runs/<experiment>/run_level.jsonl を条件ごとに集計する。

使い方: uv run python -m felai.metrics.summarize gate1_3
"""
import sys

import pandas as pd


def summarize(exp):
    df = pd.read_json(f"runs/{exp}/run_level.jsonl", lines=True)
    g = df.groupby(["policy", "budget_ratio", "generation"])
    out = g.agg(n_chains=("chain_seed", "nunique"), G=("G_g", "mean"), G_sd=("G_g", "std"),
                R=("R_g", "mean"), F_mem=("F_mem_g", "mean"), F_use=("F_use_g", "mean"),
                unsupported=("unsupported_needed", "mean"), mem_tokens=("memory_tokens", "mean"),
                B=("B_transfer", "mean"), build_tokens=("build_tokens", "mean"),
                build_s=("build_time_s", "mean"), eval_s=("eval_time_s", "mean"),
                peak_GB=("peak_RAM_GB", "max")).round(3)
    return df, out


if __name__ == "__main__":
    exp = sys.argv[1]
    df, out = summarize(exp)
    pd.set_option("display.width", 250)
    print(out.to_string())
    out.to_csv(f"results/{exp}_summary.csv")

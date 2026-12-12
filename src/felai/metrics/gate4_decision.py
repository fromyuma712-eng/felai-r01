"""Gate 4c の Go/No-Go とモデル選択（事前登録 2026-09-24 の規則）を計算する。

使い方: uv run python -m felai.metrics.gate4_decision gate4c gate4c_14b
"""
import math
import sys

import pandas as pd

Z = 1.96 + 0.8416  # α=0.05 両側, 検出力 0.8


def analyze(exp):
    df = pd.read_json(f"runs/{exp}/run_level.jsonl", lines=True)
    llm = df[df.policy.isin(["llm_extractive", "llm_abstractive"])]
    mean_G = llm.G_g.mean()
    # chain × budget ごとの世代差 ΔG = G1 − G0、その方策間差 D = ΔG_abs − ΔG_ext
    piv = llm.pivot_table(index=["chain_seed", "budget_ratio", "policy"], columns="generation", values="G_g")
    piv["dG"] = piv[1] - piv[0]
    d = piv["dG"].unstack("policy")
    D = (d["llm_abstractive"] - d["llm_extractive"]).dropna()
    sd = D.std(ddof=1)
    by = llm.groupby(["policy", "budget_ratio", "generation"]).agg(
        G=("G_g", "mean"), R=("R_g", "mean"), F_mem=("F_mem_g", "mean"), F_use=("F_use_g", "mean"),
        build_s=("build_time_s", "mean"), eval_s=("eval_time_s", "mean")).round(3)
    return {"exp": exp, "model": df.model_repo.iloc[0], "mean_G_llm": round(mean_G, 4), "n_units": len(D),
            "D_mean": round(D.mean(), 4), "D_sd": round(sd, 4),
            "MDE_at": {n: round(Z * sd / math.sqrt(n), 3) for n in (10, 20, 30)},
            "sec_per_chain_gen": round((llm.build_time_s + llm.eval_time_s).mean(), 1)}, by


if __name__ == "__main__":
    pd.set_option("display.width", 200)
    res = []
    for exp in sys.argv[1:]:
        r, by = analyze(exp)
        res.append(r)
        print(f"== {exp}: {r}")
        print(by.to_string())
    best = max(res, key=lambda r: r["mean_G_llm"])
    go = best["mean_G_llm"] >= 0.10
    print(f"\n選択モデル: {best['model']}（LLM方策の平均G = {best['mean_G_llm']}）")
    print("判定:", "Go（主解析を実行）" if go else "No-Go for primary（G が床に張り付いている。副次指標のみ解析）")

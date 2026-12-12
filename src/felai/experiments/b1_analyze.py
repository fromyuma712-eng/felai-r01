"""Research 01B-B1 の解析（事前登録 §3・§4 のとおり）。

使い方: uv run python -m felai.experiments.b1_analyze r01b_b1
"""
import sys

import numpy as np
import pandas as pd

RNG = np.random.default_rng(20260925)
N_BOOT = 10_000


def boot_ci(stat, chains):
    idx = np.array(chains)
    vals = []
    for _ in range(N_BOOT):
        s = RNG.choice(idx, size=len(idx), replace=True)
        v = stat(s)
        if v is not None and np.isfinite(v):
            vals.append(v)
    return (float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))) if vals else (np.nan, np.nan)


def main(exp):
    df = pd.read_json(f"runs/{exp}/run_level.jsonl", lines=True)
    nomem = df[df.variant == "NOMEM"].set_index(["model_repo", "chain_seed"]).G_g
    rows = []
    for (model, ratio), d in df[df.variant != "NOMEM"].groupby(["model_repo", "budget_ratio"]):
        G = d.pivot(index="chain_seed", columns="variant", values="G_g")
        G["NOMEM"] = [nomem[(model, c)] for c in G.index]
        chains = list(G.index)

        def H(variant, s):
            num = G.loc[s, variant].mean() - G.loc[s, "NOMEM"].mean()
            den = G.loc[s, "REF"].mean() - G.loc[s, "NOMEM"].mean()
            return num / den if den > 0 else None

        for v in ("V1a", "V1b", "V2"):
            dG = (G[v] - G["V0"])
            rows.append({
                "model": model.split("/")[-1], "budget": ratio, "contrast": f"{v}-V0",
                "dG_mean": round(dG.mean(), 4),
                "dG_CI": tuple(round(x, 4) for x in boot_ci(lambda s: (G.loc[s, v] - G.loc[s, "V0"]).mean(), chains)),
                "dH_mean": round(H(v, chains) - H("V0", chains), 4) if H(v, chains) is not None else None,
                "dH_CI": tuple(round(x, 4) for x in boot_ci(
                    lambda s: (H(v, s) - H("V0", s)) if H(v, s) is not None else None, chains)),
            })
        summ = d.groupby("variant")[["G_g", "G_oracle", "R_g", "F_mem_g", "F_use_g", "n_true",
                                     "n_false_nonexistent", "n_false_wrong_value", "memory_lines"]].mean().round(3)
        summ["H"] = [round(H(v, chains), 3) if H(v, chains) is not None else None for v in summ.index]
        print(f"\n== {model.split('/')[-1]}  budget {ratio}×  (chains={len(chains)}, NOMEM G={G['NOMEM'].mean():.3f})")
        print(summ.to_string())
    res = pd.DataFrame(rows)
    pd.set_option("display.width", 200)
    print("\n== 対比（chain 対応, 95% CI はブートストラップ）")
    print(res.to_string(index=False))
    res.to_csv(f"results/{exp}_contrasts.csv", index=False)

    v2 = res[res.contrast == "V2-V0"]
    meaningful = v2[(v2.dG_CI.apply(lambda c: c[0] > 0) & (v2.dG_mean >= 0.10)) |
                    (v2.dH_CI.apply(lambda c: c[0] > 0) & (v2.dH_mean >= 0.15))]
    no_go = all((c[1] < 0.10) for c in v2.dG_CI) and all((c[1] < 0.15) for c in v2.dH_CI)
    print("\n判定:")
    if no_go:
        print("  全セルで ΔG(V2−V0) の CI 上限 < 0.10 かつ ΔH の CI 上限 < 0.15 → 検証器は G を改善できない（Research 01 に検証器を入れない）")
    elif len(meaningful):
        print("  意味のある改善があるセル:", meaningful[["model", "budget", "dG_mean", "dH_mean"]].to_dict("records"))
        for _, r in meaningful.iterrows():
            for v in ("V1a", "V1b"):
                x = res[(res.model == r.model) & (res.budget == r.budget) & (res.contrast == f"{v}-V0")].dG_mean.iloc[0]
                print(f"   {r.model} {r.budget}×: 回収率({v}) = {x / r.dG_mean:.2f}")
    else:
        print("  No-Go 条件（CI 上限が基準未満）も、意味のある改善（CI 下限 > 0 かつ基準以上）も満たさない → 判定保留（chain 不足）")


if __name__ == "__main__":
    main(sys.argv[1])

"""保存済みの Memory 本文（researcher_archive）と評価出力（task_level の answer_raw）から指標を再計算する。

指標の定義を修正したとき（例: 2026-09-24 の modifier 表記の正規化）に、LLM を再実行せずに全 run を同じ定義で
計算し直すために使う。G_g（答えの完全一致）は変わらない。探索的指標 G_oracle も出力する。

使い方: uv run python -m felai.metrics.recompute gate4c gate4c_14b
"""
import glob
import json
import sys

import pandas as pd

from felai.memory.core import Memory, parse_rules
from felai.metrics.metrics import memory_metrics, usage_metrics
from felai.tasks.alchemy import build_chain, rules_needed


def recompute(exp):
    runs = {json.loads(l)["run_id"]: json.loads(l) for l in open(f"runs/{exp}/run_level.jsonl")}
    tasks = {}
    for l in open(f"runs/{exp}/task_level.jsonl"):
        t = json.loads(l)
        tasks.setdefault(t["run_id"], []).append(t)
    cache, rows = {}, []
    for p in glob.glob(f"data/researcher_archive/{exp}/memories/*.json"):
        rid = p.split("/")[-1][:-5]
        d, r = json.load(open(p)), runs[rid]
        s = r["chain_seed"]
        if s not in cache:
            w, ex, ev = build_chain(s)
            cache[s] = (w, {e["text"]: e["item"] for g in ex for e in g if e["item"]}, ev)
        w, t2i, ev = cache[s]
        mem = Memory(tuple(d["memory_lines"]))
        mm, rec = memory_metrics(mem, w, t2i)
        res = [{"task_id": t["task_id"], "stated_rules": [list(x) for x in parse_rules(t["answer_raw"])]}
               for t in tasks[rid]]
        um = usage_metrics(res, ev, w, rec)
        g_oracle = sum(rules_needed(tuple(t["item"]), w) <= rec for t in ev) / len(ev)
        rows.append({"experiment": exp, "model": r["model_repo"], "chain_seed": s, "policy": r["policy"],
                     "budget_ratio": r["budget_ratio"], "generation": r["generation"], "G_g": r["G_g"],
                     "G_oracle": g_oracle, **mm, **um, "memory_tokens": r["memory_tokens"],
                     "build_tokens": r["build_tokens"], "build_time_s": r["build_time_s"]})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    pd.set_option("display.width", 220)
    for exp in sys.argv[1:]:
        df = recompute(exp)
        df.to_csv(f"results/{exp}_recomputed.csv", index=False)
        s = df.groupby(["policy", "budget_ratio", "generation"])[
            ["G_g", "G_oracle", "R_g", "F_mem_g", "F_use_g", "n_asserted"]].mean().round(3)
        print(f"== {exp} ({df.model.iloc[0]}, {df.chain_seed.nunique()} chains)")
        print(s.to_string())

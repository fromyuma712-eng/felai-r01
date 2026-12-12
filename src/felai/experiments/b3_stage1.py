"""Research 01B-B3 Stage 1: Abstractive の保持不足の内訳（B1 の保存済み出力の再分析。LLM は実行しない）

G0 の経験から読み取れる真の規則（= REF が書く規則）のうち、LLM Abstractive の Memory（V0）に正しく残らなかったものを
次の優先順で1つの区分に分類する。
  Retained               : Memory に正しく残った
  Budget cut (duplicate) : 生出力には正しく書かれていたが予算で切られた。切断点より前に重複行がある
  Budget cut (other)     : 生出力には正しく書かれていたが予算で切られた（重複以外の行が枠を占めた）
  Wrong substitute       : 生出力でその対象に誤った値を書いた（正しい値の行はない）
  Malformed              : 対象名を含む行はあるが、規則として読めない
  Omission (gen cap)     : 生出力に対象が現れず、生成が上限トークンに達していた
  Omission (stopped)     : 生出力に対象が現れず、生成は上限前に自ら終了していた

使い方: uv run python -m felai.experiments.b3_stage1 r01b_b1
"""
import collections
import glob
import json
import re
import sys
from pathlib import Path

import pandas as pd
from huggingface_hub import snapshot_download
from mlx_lm.tokenizer_utils import load as load_tokenizer

from felai.memory.core import parse_rules
from felai.tasks.alchemy import build_chain, rules_revealed

CATS = ["Retained", "Budget cut (duplicate)", "Budget cut (other)", "Wrong substitute", "Malformed",
        "Omission (gen cap)", "Omission (stopped)"]


def classify(raw_lines, mem_lines, available, hit_cap):
    mem_rules = set(parse_rules("\n".join(mem_lines)))
    parsed = [(ln, parse_rules(ln)) for ln in raw_lines]
    n_kept = len(mem_lines)
    out = {}
    for rule in available:
        key = (rule[0], rule[1])
        if rule in mem_rules:
            out[rule] = "Retained"
            continue
        pos = [i for i, (_, r) in enumerate(parsed) if r and r[0] == rule]
        if pos:
            before = [r[0] for _, r in parsed[:n_kept] if r]
            dup = len(before) != len(set(before))
            out[rule] = "Budget cut (duplicate)" if dup else "Budget cut (other)"
        elif any(r and (r[0][0], r[0][1]) == key for _, r in parsed):
            out[rule] = "Wrong substitute"
        elif any(re.search(rf"\b{re.escape(rule[1])}\b", ln) for ln in raw_lines):
            out[rule] = "Malformed"
        else:
            out[rule] = "Omission (gen cap)" if hit_cap else "Omission (stopped)"
    return out


def main(exp):
    runs = {json.loads(l)["run_id"]: json.loads(l) for l in open(f"runs/{exp}/run_level.jsonl")}
    toks = {}
    rows = []
    for p in glob.glob(f"data/researcher_archive/{exp}/memories/*.json"):
        d = json.load(open(p))
        if d["variant"] != "V0":
            continue
        r = runs[Path(p).stem]
        if d["model"] not in toks:
            toks[d["model"]] = load_tokenizer(Path(snapshot_download(d["model"], revision=r["model_revision"])))
        world, exps, _ = build_chain(d["chain_seed"])
        available = set().union(*(rules_revealed(tuple(e["item"]), world) for e in exps[0] if e["item"]))
        raw_text = d["build_raw_outputs"][0]
        cap = r["B_transfer"] + 64  # LLMAbstractive の max_tokens
        hit_cap = len(toks[d["model"]].encode(raw_text)) >= cap - 2
        cls = classify(d["candidate_lines"], d["memory_lines"], available, hit_cap)
        c = collections.Counter(cls.values())
        rows.append({"model": d["model"].split("/")[-1], "budget": d["budget_ratio"], "chain": d["chain_seed"],
                     "available": len(available), "hit_gen_cap": hit_cap,
                     "raw_lines": len(d["candidate_lines"]), "memory_lines": len(d["memory_lines"]),
                     **{k: c.get(k, 0) for k in CATS}})
    df = pd.DataFrame(rows).sort_values(["model", "budget", "chain"])
    df.to_csv(f"results/{exp}_b3_stage1.csv", index=False)
    pd.set_option("display.width", 220)
    agg = df.groupby(["model", "budget"])[["available"] + CATS + ["raw_lines", "memory_lines"]].mean().round(2)
    agg["hit_gen_cap_chains"] = df.groupby(["model", "budget"]).hit_gen_cap.sum()
    print(agg.to_string())
    lost = agg[CATS[1:]].sum(axis=1)
    print("\n失われた真の規則の内訳（割合）")
    print((agg[CATS[1:]].div(lost, axis=0) * 100).round(1).to_string())


if __name__ == "__main__":
    main(sys.argv[1])

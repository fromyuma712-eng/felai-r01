"""Research 01B-B1: 検証器の効果の上限（事前登録: papers/preregistration_r01b.md）

各 (モデル, chain, 予算) で LLM Abstractive を G0 で1回だけ構築し、同じ生出力から次の Memory を作って同じ Solver で評価する。
  V0  : 除去なし（予算で切り詰める）
  V1a : 記号的検証（対象が経験で観測されているか）→ 切り詰め
  V1b : 記号的検証（対象と値が経験の観測と一致するか）→ 切り詰め
  V2  : 正解による除去（参照上限。Oracle）→ 切り詰め
  REF : Reference Abstractive（H の分母に使う到達可能性能）
chain ごとに No Memory も評価する（H の G_0）。

使い方: uv run python -m felai.experiments.b1_verifier --config configs/r01b_b1.yaml
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import time
import uuid

import yaml

from felai.evaluation.evaluator import evaluate_all
from felai.llm import LLM
from felai.memory.core import Memory, fit_to_budget, parse_rules
from felai.metrics.metrics import memory_metrics, usage_metrics
from felai.policies.filters import filter_v1a, filter_v1b
from felai.policies.policies import ChildContext, LLMAbstractive, ReferenceAbstractive
from felai.runlog.meta import base_meta, swap_used_mb, thermal_state
from felai.tasks.alchemy import TASK_GENERATOR_VERSION, build_chain, rules_needed, rules_revealed


def filter_v2(lines, world):
    """正解表で偽の規則を除く（Oracle）。元の表記を残し、同じ対象は最初の真の行だけ残す。"""
    truth, out, keys = set(world.rules()), [], set()
    for ln in lines:
        r = parse_rules(ln)
        if r and r[0] in truth and (r[0][0], r[0][1]) not in keys:
            keys.add((r[0][0], r[0][1]))
            out.append(ln)
    return out


def false_types(memory, world, seen_keys):
    truth = set(world.rules())
    keys = {(a, v) for a, v, _, _ in truth}
    c = collections.Counter()
    for r in dict.fromkeys(parse_rules(memory.text())):
        if r in truth:
            c["n_true"] += 1
        elif (r[0], r[1]) not in keys:
            c["n_false_nonexistent"] += 1
        elif (r[0], r[1]) in seen_keys:
            c["n_false_wrong_value"] += 1
        else:
            c["n_false_unobserved"] += 1
    return {k: c.get(k, 0) for k in ("n_true", "n_false_nonexistent", "n_false_wrong_value", "n_false_unobserved")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    cfg = yaml.safe_load(open(ap.parse_args().config))
    exp = cfg["experiment"]
    out = os.path.join("runs", exp)
    os.makedirs(out, exist_ok=True)
    arch = os.path.join("data", "researcher_archive", exp, "memories")
    os.makedirs(arch, exist_ok=True)
    run_path, task_path = os.path.join(out, "run_level.jsonl"), os.path.join(out, "task_level.jsonl")
    done = set()
    if os.path.exists(run_path):
        for ln in open(run_path):
            r = json.loads(ln)
            done.add((r["model_repo"], r["chain_seed"], r["budget_ratio"], r["variant"]))

    def write(path, row):
        with open(path, "a") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    for m in cfg["models"]:
        llm = LLM(m["repo"], m["revision"])
        print(f"model {llm.repo} @ {llm.revision[:10]}", flush=True)
        for seed in cfg["chains"]:
            world, exps, ev = build_chain(seed)
            t2i = {e["text"]: e["item"] for g in exps for e in g if e["item"]}
            texts0 = [e["text"] for e in exps[0]]
            seen = set().union(*(rules_revealed(tuple(e["item"]), world) for e in exps[0] if e["item"]))
            seen_keys = {(a, v) for a, v, _, _ in seen}
            L = llm.count(world.canonical_text())
            B_read = round(cfg["B_read_ratio"] * L)

            def evaluate(variant, ratio, B, lines, build_calls, build_s):
                if (llm.repo, seed, ratio, variant) in done:
                    return
                fit = fit_to_budget(lines, B, llm.count, "abstractive")
                mem = fit.memory
                mm, rec = memory_metrics(mem, world, t2i)
                t0 = time.perf_counter()
                res = evaluate_all(llm, mem, ev, B_read, llm.count)
                eval_s = time.perf_counter() - t0
                um = usage_metrics(res, ev, world, rec)
                G = sum(r["correct"] for r in res) / len(res)
                g_oracle = sum(rules_needed(tuple(t["item"]), world) <= rec for t in ev) / len(ev)
                rid = str(uuid.uuid4())
                row = {"run_id": rid, **base_meta(), "experiment": exp, "model_repo": llm.repo,
                       "model_revision": llm.revision, "task_generator_version": TASK_GENERATOR_VERSION,
                       "chain_seed": seed, "generation": 0, "budget_ratio": ratio, "variant": variant,
                       "B_transfer": B, "B_read": B_read, "L_canon": L, "memory_tokens": fit.tokens,
                       "memory_lines": len(mem.lines), "candidate_lines": len(lines),
                       "build_input_tokens": sum(c.prompt_tokens for c in build_calls),
                       "build_output_tokens": sum(c.output_tokens for c in build_calls),
                       "build_time_s": round(build_s, 3), "eval_time_s": round(eval_s, 3),
                       "swap_after_MB": swap_used_mb(), "thermal_state": thermal_state(),
                       "n_eval": len(res), "G_g": G, "G_oracle": g_oracle, **mm, **um,
                       **false_types(mem, world, seen_keys)}
                write(run_path, row)
                for r in res:
                    c = r.pop("call")
                    write(task_path, {"run_id": rid, "experiment": exp, "model_repo": llm.repo, "chain_seed": seed,
                                      "budget_ratio": ratio, "variant": variant, **r,
                                      "input_tokens": c.prompt_tokens, "output_tokens": c.output_tokens})
                with open(os.path.join(arch, f"{rid}.json"), "w") as f:
                    json.dump({"model": llm.repo, "chain_seed": seed, "budget_ratio": ratio, "variant": variant,
                               "memory_lines": list(mem.lines), "candidate_lines": list(lines),
                               "build_raw_outputs": [c.text for c in build_calls]}, f, ensure_ascii=False)
                print(f"  seed={seed} B={ratio:<4} {variant:4s} G={G:.3f} Gor={g_oracle:.3f} R={mm['R_g']:.2f} "
                      f"Fmem={mm['F_mem_g']:.2f} Fuse={um['F_use_g']:.2f} mem={fit.tokens}/{B} eval={eval_s:.1f}s",
                      flush=True)

            evaluate("NOMEM", 0, 0, [], [], 0.0)
            for ratio in cfg["budget_ratios"]:
                B = round(ratio * L)
                if all((llm.repo, seed, ratio, v) in done for v in ("V0", "V1a", "V1b", "V2", "REF")):
                    continue
                ctx = ChildContext(0, Memory(), tuple(exps[0]), B)
                t0 = time.perf_counter()
                built = LLMAbstractive().build(ctx, llm.count, llm)
                build_s = time.perf_counter() - t0
                raw = built.lines
                evaluate("V0", ratio, B, raw, built.calls, build_s)
                evaluate("V1a", ratio, B, filter_v1a(raw, texts0), built.calls, build_s)
                evaluate("V1b", ratio, B, filter_v1b(raw, texts0), built.calls, build_s)
                evaluate("V2", ratio, B, filter_v2(raw, world), built.calls, build_s)
                ref = ReferenceAbstractive(world, t2i, seed).build(ctx, llm.count)
                evaluate("REF", ratio, B, ref.lines, [], 0.0)
        del llm
    print("finished", exp)


if __name__ == "__main__":
    main()

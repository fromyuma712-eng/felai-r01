"""世代を進めて Memory 構築と評価を行い、run-level / task-level の記録を書く（プロトコル §8・§15）。

使い方:
    uv run python -m felai.runner --config configs/gate3.yaml
同じ config を再実行すると、完了済みの (chain, policy, budget) を飛ばして続きから再開する。
"""
from __future__ import annotations

import argparse
import json
import os
import time
import uuid

import yaml

from felai.evaluation.evaluator import evaluate_all
from felai.memory.core import Memory
from felai.metrics.metrics import memory_metrics, usage_metrics
from felai.policies.policies import (ChildContext, FullRawMemory, GoldMemory, LLMAbstractive, LLMExtractive,
                                     NoMemory, ReferenceAbstractive, ReferenceExtractive, build_memory)
from felai.runlog.meta import base_meta, swap_used_mb, thermal_state
from felai.tasks.alchemy import TASK_GENERATOR_VERSION, build_chain

ARCHIVE_ROOT = os.path.join("data", "researcher_archive")


def make_policy(name, world, text_to_item, seed):
    return {
        "no_memory": lambda: NoMemory(),
        "full_raw": lambda: FullRawMemory(),
        "gold": lambda: GoldMemory(world),
        "ref_extractive": lambda: ReferenceExtractive(world, text_to_item),
        "ref_abstractive": lambda: ReferenceAbstractive(world, text_to_item, seed),
        "llm_extractive": lambda: LLMExtractive(),
        "llm_abstractive": lambda: LLMAbstractive(),
    }[name]()


def archive_chain(exp, seed, world, exps, evaluation):
    """研究者専用の保存（Agent runtime へは渡さない）。"""
    d = os.path.join(ARCHIVE_ROOT, exp)
    os.makedirs(d, exist_ok=True)
    p = os.path.join(d, f"chain_{seed}.json")
    if not os.path.exists(p):
        with open(p, "w") as f:
            json.dump({"world": world.__dict__, "experiences": exps, "evaluation": evaluation}, f, ensure_ascii=False)


def run_chain(llm, policy_name, seed, ratio, cfg, exp, write_run, write_task):
    env = cfg.get("env", {})
    world, exps, evaluation = build_chain(seed, **env)
    archive_chain(exp, seed, world, exps, evaluation)
    text_to_item = {e["text"]: e["item"] for g in exps for e in g if e["item"]}
    L_canon = llm.count(world.canonical_text())
    B_transfer = round(ratio * L_canon)
    B_read = round(cfg["B_read_ratio"] * L_canon)
    policy = make_policy(policy_name, world, text_to_item, seed)
    banned = {t["question"] for t in evaluation} | {t["task_id"] for t in evaluation}

    memory = Memory()
    for g in range(cfg["generations"]):
        ctx = ChildContext(g, memory, tuple(exps[g]), B_transfer)
        # 汚染検査: 評価の質問・ID が構築入力に含まれないこと
        ctx_text = memory.text() + "\n".join(e["text"] for e in ctx.experiences)
        assert not any(b in ctx_text for b in banned), "evaluation contamination in build input"

        swap0 = swap_used_mb()
        t0 = time.perf_counter()
        fit, res = build_memory(policy, ctx, llm.count, llm)
        build_s = time.perf_counter() - t0
        memory = fit.memory
        digest = memory.digest()

        mm, recoverable = memory_metrics(memory, world, text_to_item)
        t1 = time.perf_counter()
        # 予算外の比較条件（Full Raw / Gold）は B_read も適用しない（Gate 3 の定義）
        b_read = 10 ** 9 if getattr(policy, "unbudgeted", False) else B_read
        results = evaluate_all(llm, memory, evaluation, b_read, llm.count)
        eval_s = time.perf_counter() - t1
        assert memory.digest() == digest, "evaluation modified memory"
        um = usage_metrics(results, evaluation, world, recoverable)

        run_id = str(uuid.uuid4())
        G = sum(r["correct"] for r in results) / len(results)
        calls = res.calls
        row = {
            "run_id": run_id, **base_meta(), "experiment": exp,
            "model_repo": llm.repo, "model_revision": llm.revision,
            "task_generator_version": TASK_GENERATOR_VERSION, "chain_seed": seed, "temperature": 0.0,
            "generation": g, "policy": policy_name, "budget_ratio": ratio,
            "B_transfer": B_transfer, "B_read": B_read, "L_canon": L_canon,
            "memory_tokens": fit.tokens, "memory_lines": len(memory.lines), "dropped_lines": fit.dropped_lines,
            "dropped_tokens": fit.dropped_tokens, "memory_digest": digest,
            "build_input_tokens": sum(c.prompt_tokens for c in calls),
            "build_output_tokens": sum(c.output_tokens for c in calls),
            "build_tokens": sum(c.prompt_tokens + c.output_tokens for c in calls),
            "build_time_s": round(build_s, 3),
            "build_prompt_hash": calls[0].prompt_hash if calls else None,
            "eval_input_tokens": sum(r["call"].prompt_tokens for r in results),
            "eval_output_tokens": sum(r["call"].output_tokens for r in results),
            "eval_time_s": round(eval_s, 3),
            "peak_RAM_GB": max([c.peak_GB for c in calls] + [r["call"].peak_GB for r in results] + [0]),
            "swap_before_MB": swap0, "swap_after_MB": swap_used_mb(), "thermal_state": thermal_state(),
            "n_eval": len(results), "G_g": G, "accuracy": G, **mm, **um,
        }
        write_run(row)
        # 監査用（研究者専用）: 構築された Memory の本文と LLM の生出力
        d = os.path.join(ARCHIVE_ROOT, exp, "memories")
        os.makedirs(d, exist_ok=True)
        with open(os.path.join(d, f"{run_id}.json"), "w") as f:
            json.dump({"chain_seed": seed, "policy": policy_name, "budget_ratio": ratio, "generation": g,
                       "memory_lines": list(memory.lines), "build_raw_outputs": [c.text for c in calls]},
                      f, ensure_ascii=False)
        for r in results:
            c = r.pop("call")
            write_task({"run_id": run_id, "experiment": exp, "chain_seed": seed, "generation": g,
                        "policy": policy_name, "budget_ratio": ratio, **r,
                        "input_tokens": c.prompt_tokens, "output_tokens": c.output_tokens,
                        "total_time_s": c.total_s, "prompt_hash": c.prompt_hash})
        print(f"  seed={seed} {policy_name:16s} B={ratio:<4} g={g} G={G:.3f} R={mm['R_g']:.2f} "
              f"Fmem={mm['F_mem_g']:.2f} Fuse={um['F_use_g']:.2f} mem={fit.tokens}/{B_transfer} "
              f"build={build_s:.1f}s eval={eval_s:.1f}s", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    a = ap.parse_args()
    cfg = yaml.safe_load(open(a.config))
    exp = cfg["experiment"]
    out = os.path.join("runs", exp)
    os.makedirs(out, exist_ok=True)
    run_path, task_path = os.path.join(out, "run_level.jsonl"), os.path.join(out, "task_level.jsonl")

    done = set()
    if os.path.exists(run_path):
        for ln in open(run_path):
            r = json.loads(ln)
            if r["generation"] == cfg["generations"] - 1:
                done.add((r["chain_seed"], r["policy"], r["budget_ratio"]))

    from felai.llm import LLM
    llm = LLM(cfg["model"]["repo"], cfg["model"].get("revision"))
    print(f"model {llm.repo} @ {llm.revision[:10]}", flush=True)

    def writer(path):
        def w(row):
            with open(path, "a") as f:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        return w

    for seed in cfg["chains"]:
        for policy in cfg["policies"]:
            ratios = [None] if policy in ("no_memory", "full_raw", "gold") else cfg["budget_ratios"]
            for ratio in ratios:
                r = ratio if ratio is not None else 0
                if (seed, policy, r) in done:
                    continue
                run_chain(llm, policy, seed, r, cfg, exp, writer(run_path), writer(task_path))
    print("finished", exp)


if __name__ == "__main__":
    main()

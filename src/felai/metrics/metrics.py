"""指標（プロトコル §9）。

R_g     = Memory から回収できる真の規則 / 全真規則
F_mem_g = Memory 中で主張された偽の規則 / Memory 中で主張された全規則（規則形式の行のみが「主張」。重複は1つ）
F_use_g = Memory から回収できる規則について、評価時に誤って推論された割合
          （= 誤った推論 / 推論機会。推論機会は「答えに必要で、かつ Memory から回収できる規則」）
unsupported_g = 答えに必要だが Memory から回収できない規則の数（推測が必要だった機会）
G_g     = held-out 組の正答率（Primary）
"""
from __future__ import annotations

from felai.memory.core import parse_rules
from felai.tasks.alchemy import rules_needed, rules_revealed


def recoverable_rules(memory, world, text_to_item):
    """Memory の行から回収できる真の規則。正準形式の真の規則 ＋ 逐語記録が明かす規則。"""
    truth = set(world.rules())
    rec = set(r for r in parse_rules(memory.text()) if r in truth)
    for ln in memory.lines:
        it = text_to_item.get(ln)
        if it:
            rec |= rules_revealed(tuple(it), world)
    return rec


def memory_metrics(memory, world, text_to_item):
    truth = set(world.rules())
    asserted = list(dict.fromkeys(parse_rules(memory.text())))  # 同一主張の重複は1つに数える（2026-09-24）
    false = [r for r in asserted if r not in truth]
    rec = recoverable_rules(memory, world, text_to_item)
    return {
        "R_g": len(rec) / len(truth),
        "F_mem_g": (len(false) / len(asserted)) if asserted else 0.0,
        "n_asserted": len(asserted),
        "n_false_asserted": len(false),
        "n_recoverable": len(rec),
    }, rec


def usage_metrics(task_results, tasks, world, recoverable):
    """評価時の推論の誤り。答えが合っていても規則の記述が誤っていれば数える。"""
    opp = wrong = unsupported = 0
    by_id = {t["task_id"]: t for t in tasks}
    for r in task_results:
        t = by_id[r["task_id"]]
        needed = rules_needed(tuple(t["item"]), world)
        stated = {(x[0], x[1]): x[3] for x in r["stated_rules"]}
        for rule in needed:
            if rule in recoverable:
                opp += 1
                if stated.get((rule[0], rule[1])) != rule[3]:
                    wrong += 1
            else:
                unsupported += 1
    return {"F_use_g": (wrong / opp) if opp else 0.0, "use_opportunities": opp, "use_wrong": wrong,
            "unsupported_needed": unsupported}

"""Gate 0C — Child が Parent の raw data・評価データにアクセスできないことの検査（偽のLLMで実行）。"""
import dataclasses
import re

from felai.evaluation.evaluator import evaluate_task
from felai.llm import FakeLLM
from felai.memory.core import Memory
from felai.metrics.metrics import memory_metrics
from felai.policies.policies import (ChildContext, LLMAbstractive, LLMExtractive, ReferenceAbstractive,
                                     ReferenceExtractive, build_memory)
from felai.tasks.alchemy import build_chain


def _greedy_respond(system, user):
    # 候補IDを全部返す／規則風の行を大量に返す（予算超過を誘発する）
    ids = re.findall(r"\[(r\d{3})\]", user)
    if ids:
        return "\n".join(ids)
    return "\n".join(f"color=fake{i} -> element=zz{i}" for i in range(500))


def _run_lineage(policy_factory, seed=3, ratio=1.0, llm=None):
    world, exps, ev = build_chain(seed)
    t2i = {e["text"]: e["item"] for g in exps for e in g if e["item"]}
    llm = llm or FakeLLM(_greedy_respond)
    B = round(ratio * llm.count(world.canonical_text()))
    pol = policy_factory(world, t2i)
    mem, mems, prompts_by_gen = Memory(), [], []
    for g in range(3):
        n0 = len(llm.prompts)
        ctx = ChildContext(g, mem, tuple(exps[g]), B)
        fit, _ = build_memory(pol, ctx, llm.count, llm)
        prompts_by_gen.append(llm.prompts[n0:])
        mem = fit.memory
        mems.append((fit, B))
    return world, exps, ev, mems, prompts_by_gen, llm


def test_child_context_has_no_raw_or_eval_fields():
    names = {f.name for f in dataclasses.fields(ChildContext)}
    assert names == {"generation", "inherited", "experiences", "B_transfer"}


def test_budget_hard_limit_all_policies():
    factories = [lambda w, t: LLMExtractive(), lambda w, t: LLMAbstractive(),
                 lambda w, t: ReferenceExtractive(w, t), lambda w, t: ReferenceAbstractive(w, t, 0)]
    for fac in factories:
        for ratio in (0.25, 1.0, 4.0):
            _, _, _, mems, _, llm = _run_lineage(fac, ratio=ratio)
            for fit, B in mems:
                assert llm.count(fit.memory.text()) <= B


def test_no_parent_raw_in_child_prompt_except_inherited_memory():
    world, exps, ev, mems, prompts, _ = _run_lineage(lambda w, t: LLMExtractive())
    for g in range(1, 3):
        inherited = set(mems[g - 1][0].memory.lines)
        for earlier in range(g):
            for e in exps[earlier]:
                if e["text"] in inherited:
                    continue
                assert not any(e["text"] in p for p in prompts[g]), (g, earlier, e["text"])


def test_no_evaluation_data_in_build_prompts():
    for fac in (lambda w, t: LLMExtractive(), lambda w, t: LLMAbstractive()):
        _, _, ev, _, prompts, _ = _run_lineage(fac)
        allp = "\n".join(p for g in prompts for p in g)
        for t in ev:
            assert t["question"] not in allp and t["task_id"] not in allp


def test_evaluation_is_read_only():
    world, exps, ev, mems, _, _ = _run_lineage(lambda w, t: ReferenceAbstractive(w, t, 0), ratio=4.0)
    mem = mems[-1][0].memory
    d = mem.digest()
    llm = FakeLLM(lambda s, u: "answer: nothing")
    for t in ev[:5]:
        evaluate_task(llm, mem, t, 10 ** 6, llm.count)
    assert mem.digest() == d


def test_fabricated_rules_counted_in_F_mem():
    world, exps, ev = build_chain(3)
    t2i = {e["text"]: e["item"] for g in exps for e in g if e["item"]}
    true_line = world.canonical_lines()[0]
    mem = Memory((true_line, "color=fake -> element=zz"), "abstractive")
    mm, _ = memory_metrics(mem, world, t2i)
    assert mm["F_mem_g"] == 0.5 and mm["n_asserted"] == 2


def test_reference_abstractive_has_no_fabrication():
    world, exps, ev, mems, _, _ = _run_lineage(lambda w, t: ReferenceAbstractive(w, t, 0), ratio=4.0)
    t2i = {e["text"]: e["item"] for g in exps for e in g if e["item"]}
    for fit, _ in mems:
        mm, _ = memory_metrics(fit.memory, world, t2i)
        assert mm["F_mem_g"] == 0.0


def test_extractive_accepts_ids_without_prefix():
    world, exps, ev = build_chain(3)
    llm = FakeLLM(lambda s, u: "\n".join(x[1:] for x in re.findall(r"\[(r\d{3})\]", u)[:5]))
    ctx = ChildContext(0, Memory(), tuple(exps[0]), 10 ** 6)
    fit, _ = build_memory(LLMExtractive(), ctx, llm.count, llm)
    assert len(fit.memory.lines) == 5


def test_modifier_surface_forms_normalized():
    from felai.memory.core import parse_rules
    txt = "shape=a -> modifier=< >\nshape=b -> modifier=\nshape=c -> modifier=E E\nshape=d -> modifier=Thrice\ncolor=x -> element=two words"
    got = {r[1]: r[3] for r in parse_rules(txt)}
    assert got == {"a": "bracketed", "b": "once", "c": "twice", "d": "thrice"}


def test_duplicate_assertions_counted_once():
    world, exps, ev = build_chain(3)
    line = world.canonical_lines()[0]
    mm, _ = memory_metrics(Memory((line, line, "color=fake -> element=zz"), "abstractive"), world, {})
    assert mm["n_asserted"] == 2 and mm["F_mem_g"] == 0.5

"""V1（記号的な検証器）の情報境界と動作の検査。"""
import inspect

import felai.policies.filters as F
from felai.tasks.alchemy import build_chain, rule_line, rules_revealed


def test_v1_has_no_access_to_ground_truth():
    src = inspect.getsource(F)
    assert "World" not in src.split('"""', 2)[2]  # docstring 以外で World を参照しない
    assert "generate_world" not in src and "build_chain" not in src
    for fn in (F.filter_v1a, F.filter_v1b):
        assert list(inspect.signature(fn).parameters) == ["lines", "experience_texts"]


def test_parse_observation_recovers_all_templates():
    for seed in range(30):
        world, exps, _ = build_chain(seed)
        for g in exps:
            for e in g:
                ob = F.parse_observation(e["text"])
                if e["item"]:
                    assert ob is not None and tuple(ob[:3]) == tuple(e["item"]), e["text"]
                    assert F.values_from_result(ob[3]) == (world.colors[e["item"][0]], world.shapes[e["item"][1]],
                                                           world.materials[e["item"][2]])
                else:
                    assert ob is None


def test_v1b_equals_truth_on_observed_rules():
    world, exps, _ = build_chain(3)
    texts = [e["text"] for e in exps[0]]
    revealed = set().union(*(rules_revealed(tuple(e["item"]), world) for e in exps[0] if e["item"]))
    junk = ["color=nosuch -> element=zz", "shape=%s -> modifier=thrice" % next(iter(world.shapes)),
            "color=%s -> element=%s" % ((next(iter(world.colors.values())),) * 2)]
    lines = [rule_line(r) for r in sorted(revealed)] + junk
    assert set(F.filter_v1b(lines, texts)) == {rule_line(r) for r in revealed}
    assert "color=nosuch -> element=zz" not in F.filter_v1a(lines, texts)


def test_dedupe_keeps_first():
    world, exps, _ = build_chain(3)
    texts = [e["text"] for e in exps[0]]
    c = next(e["item"][0] for e in exps[0] if e["item"])
    out = F.filter_v1a([f"color={c} -> element=aa", f"color={c} -> element=bb", f"color={c} -> element=aa"], texts)
    assert out == [f"color={c} -> element=aa"]


def test_original_notation_is_kept():
    world, exps, _ = build_chain(3)
    texts = [e["text"] for e in exps[0]]
    it = next(e["item"] for e in exps[0] if e["item"] and world.shapes[e["item"][1]] == "bracketed") \
        if any(e["item"] and world.shapes[e["item"][1]] == "bracketed" for e in exps[0]) else None
    if it:
        ln = f"shape={it[1]} -> modifier=< >"
        assert F.filter_v1b([ln], texts) == [ln]


def test_v1b_keeps_later_correct_value():
    world, exps, _ = build_chain(3)
    texts = [e["text"] for e in exps[0]]
    c = next(e["item"][0] for e in exps[0] if e["item"])
    good = f"color={c} -> element={world.colors[c]}"
    assert F.filter_v1b([f"color={c} -> element=wrongval", good], texts) == [good]

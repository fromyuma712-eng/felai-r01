"""記号的な検証器 V1（Research 01B-B1）。

情報境界（事前登録）: V1 が参照してよいのは、Parent が持つ経験の本文・環境の公開定義（WORLD_DESCRIPTION と
記録の文型）・構文・重複・内部矛盾だけである。潜在規則の正解表（World）、評価データ、未観測の組の答えは参照しない。
そのため本モジュールは World を import せず、関数も World を引数に取らない（tests/test_filters.py で検査）。

V1a: 規則の対象（color / shape / material の名前）が、経験の中でその役割として観測されているものだけを残す。
V1b: V1a に加え、規則の値が観測から直接読み取れる値と一致するものだけを残す。
どちらも、重複する主張は最初の1つだけ残し、同じ対象に異なる値を主張する行は最初の1つだけ残す。
残す行は元の表記のまま返す（正準形への書き換えによる表記の差を、除去の効果と混同しないため）。
"""
from __future__ import annotations

import re

from felai.memory.core import parse_rules
from felai.tasks.alchemy import TEMPLATES

_W = r"(?P<{}>[A-Za-z-]+)"
_R = r"(?P<result>.+?)"


def _compile_templates():
    pats = []
    for fam in TEMPLATES:
        for tpl in fam:
            rx = re.escape(tpl)
            for name in ("color", "shape", "mat"):
                rx = rx.replace(re.escape("{" + name + "}"), _W.format(name))
            rx = rx.replace(re.escape("{result}"), _R)
            pats.append(re.compile("^" + rx + "$"))
    return pats


_PATTERNS = _compile_templates()


def parse_observation(text):
    """観測記録の本文を (color, shape, material, result_tokens) に分解する。観測でなければ None。"""
    for p in _PATTERNS:
        m = p.match(text.strip())
        if m:
            return m.group("color"), m.group("shape"), m.group("mat"), m.group("result").split()
    return None


def values_from_result(tokens):
    """結果の語列から、環境の公開定義に従って element・modifier・mark を読み取る。"""
    if len(tokens) < 2:
        return None
    mark, body = tokens[-1], tokens[:-1]
    if len(body) == 3 and body[0] == "<" and body[2] == ">":
        return body[1], "bracketed", mark
    if body and all(t == body[0] for t in body) and len(body) <= 3:
        return body[0], ["once", "twice", "thrice"][len(body) - 1], mark
    return None


def evidence(experience_texts):
    """経験から観測できた (役割, 名前) の集合と、(役割, 名前) -> 観測値 の対応を作る。"""
    seen, values = set(), {}
    for t in experience_texts:
        ob = parse_observation(t)
        if not ob:
            continue
        c, s, m, res = ob
        v = values_from_result(res)
        seen |= {("color", c), ("shape", s), ("material", m)}
        if v:
            values[("color", c)] = v[0]
            values[("shape", s)] = v[1]
            values[("material", m)] = v[2]
    return seen, values


def rule_lines(lines, keep=lambda r: True):
    """(元の行, 規則) の列。規則として読めない行・keep を満たさない行を除いてから、
    同じ対象の2回目以降の行を除く（照合を先に行うので、誤った値の後に正しい値があれば正しい方が残る）。"""
    out, keys = [], set()
    for ln in lines:
        r = parse_rules(ln)
        if not r or not keep(r[0]) or (r[0][0], r[0][1]) in keys:
            continue
        keys.add((r[0][0], r[0][1]))
        out.append((ln, r[0]))
    return out


def filter_v1a(lines, experience_texts):
    seen, _ = evidence(experience_texts)
    return [ln for ln, _ in rule_lines(lines, lambda r: (r[0], r[1]) in seen)]


def filter_v1b(lines, experience_texts):
    seen, values = evidence(experience_texts)
    return [ln for ln, _ in rule_lines(lines, lambda r: (r[0], r[1]) in seen and values.get((r[0], r[1])) == r[3])]

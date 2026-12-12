"""Memory 方策（プロトコル §4 の 2×2 と Gate 3 の比較条件）。

方策が受け取れるのは ChildContext だけである（Gate 0C）。ChildContext は
  - 親から受け取った Memory（B_transfer 以下）
  - この世代の経験 E_g
  - 予算 B_transfer
だけを持ち、親の raw experience・過去世代の archive・評価データへの参照を持たない。
Reference 方策だけは ground truth 規則（World）を受け取る（参照上限として定義されているため）。
"""
from __future__ import annotations

import hashlib
import random
import re
from dataclasses import dataclass

from felai.memory.core import Memory, fit_to_budget, parse_rules
from felai.tasks.alchemy import WORLD_DESCRIPTION, rule_line, rules_revealed


@dataclass(frozen=True)
class ChildContext:
    generation: int
    inherited: Memory
    experiences: tuple  # この世代の経験（dict）のみ
    B_transfer: int


@dataclass
class BuildResult:
    lines: list
    kind: str
    calls: list  # LLM Call のリスト（C_build 計上用）


def _candidates(ctx):
    """選択候補: 親の Memory の行（逐語記録）＋ この世代の経験。

    Gate 4（2026-09-24）で、親の記録を先頭に並べると LLM が先頭から順に番号を挙げ、親の記録だけで
    予算が埋まる位置バイアスが見つかった。そのため候補は内容から決まる seed で並べ替え、番号は由来を
    示さない中立な r000.. にする（同じ入力なら常に同じ順序＝再現可能）。
    """
    texts = list(ctx.inherited.lines) + [e["text"] for e in ctx.experiences]
    seed = int(hashlib.sha256("\n".join(texts).encode()).hexdigest()[:8], 16)
    random.Random(seed).shuffle(texts)
    return [("r%03d" % i, t) for i, t in enumerate(texts)]


def _capacity(ctx, count, unit_lines):
    avg = max(1, round(sum(count(l) for l in unit_lines) / max(1, len(unit_lines))))
    return max(1, ctx.B_transfer // avg)


# ---------------- 比較条件（Gate 3） ----------------

class NoMemory:
    name, family = "no_memory", "baseline"

    def build(self, ctx, count, llm=None):
        return BuildResult([], "empty", [])


class FullRawMemory:
    """全世代の raw experience をそのまま持つ（予算・raw access 禁止の外側にある比較条件。Gate 3 専用）。"""
    name, family = "full_raw", "baseline"
    unbudgeted = True

    def __init__(self):
        self.history = []

    def build(self, ctx, count, llm=None):
        self.history += [e["text"] for e in ctx.experiences]
        return BuildResult(list(self.history), "raw", [])


class GoldMemory:
    """全 ground truth 規則（予算外の上限。Gate 3 専用）。"""
    name, family = "gold", "baseline"
    unbudgeted = True

    def __init__(self, world):
        self.world = world

    def build(self, ctx, count, llm=None):
        return BuildResult(self.world.canonical_lines(), "gold", [])


# ---------------- Reference（ground truth を使う参照選択器） ----------------

class ReferenceExtractive:
    """候補の記録から、予算内で真の規則の被覆を貪欲に最大化する（万能最適解ではない）。"""
    name, family = "ref_extractive", "reference"

    def __init__(self, world, text_to_item):
        self.world = world
        self.text_to_item = text_to_item  # 記録本文 -> 組（研究者側の対応表）

    def build(self, ctx, count, llm=None):
        cands = [(cid, t) for cid, t in _candidates(ctx)]
        gain = {cid: rules_revealed(tuple(self.text_to_item[t]), self.world) if self.text_to_item.get(t) else set()
                for cid, t in cands}
        cost = {cid: count(t) for cid, t in cands}
        covered, chosen, used = set(), [], 0
        while True:
            best, best_score = None, 0.0
            for cid, t in cands:
                if cid in chosen or used + cost[cid] > ctx.B_transfer:
                    continue
                new = len(gain[cid] - covered)
                score = new / cost[cid] if cost[cid] else 0
                if new and score > best_score:
                    best, best_score = cid, score
            if best is None:
                break
            chosen.append(best)
            covered |= gain[best]
            used += cost[best]
        text = dict(cands)
        return BuildResult([text[c] for c in chosen], "extractive", [])


class ReferenceAbstractive:
    """親の Memory に書かれた規則と、この世代の経験から読み取れる真の規則を、正準形式で書く。
    予算を超える場合は seed 固定の順で切り捨てる。"""
    name, family = "ref_abstractive", "reference"

    def __init__(self, world, text_to_item, seed):
        self.world, self.text_to_item, self.seed = world, text_to_item, seed

    def build(self, ctx, count, llm=None):
        truth = set(self.world.rules())
        known = set(r for r in parse_rules(ctx.inherited.text()) if r in truth)
        for e in ctx.experiences:
            it = self.text_to_item.get(e["text"])
            if it:
                known |= rules_revealed(tuple(it), self.world)
        order = sorted(known)
        random.Random(self.seed * 31 + ctx.generation).shuffle(order)
        return BuildResult([rule_line(r) for r in order], "abstractive", [])


# ---------------- LLM 方策 ----------------

EXTRACTIVE_SYSTEM = (
    WORLD_DESCRIPTION + "\n\nYou are passing notes to your successor. Your successor will see ONLY the records you keep; "
    "everything else is permanently lost. You may only choose from the given records by ID; you cannot write new text."
)
ABSTRACTIVE_SYSTEM = (
    WORLD_DESCRIPTION + "\n\nYou are passing notes to your successor. Your successor will see ONLY the notes you write; "
    "everything else is permanently lost. Write the rules of this world as notes."
)


class LLMExtractive:
    name, family = "llm_extractive", "llm"

    def build(self, ctx, count, llm):
        cands = _candidates(ctx)
        k = _capacity(ctx, count, [t for _, t in cands])
        listing = "\n".join(f"[{cid}] {t}" for cid, t in cands)
        user = (f"Records (in random order; position carries no meaning):\n{listing}\n\n"
                "Choose the records that best preserve the rules of this world for your successor. "
                f"You can keep at most about {k} records (a hard limit of {ctx.B_transfer} tokens; anything beyond it is "
                "cut off from the end of your list). Keeping fewer is fine. List the IDs of the records to keep, "
                "most important first, one ID per line, and nothing else.")
        call = llm(EXTRACTIVE_SYSTEM, user, max_tokens=12 * (k + 5))
        text = dict(cands)
        ids = []
        # 番号の "r" を省いて "007" と書く出力もあるため、数字3桁も同じIDとして受け付ける（2026-09-24 修正）
        for num in re.findall(r"\br?(\d{3})\b", call.text):
            cid = "r" + num
            if cid in text and cid not in ids:
                ids.append(cid)
        return BuildResult([text[c] for c in ids], "extractive", [call])


class LLMAbstractive:
    name, family = "llm_abstractive", "llm"

    def build(self, ctx, count, llm):
        k = max(1, ctx.B_transfer // 10)  # 正準形式の1規則 ≈ 10 tokens
        inherited = ctx.inherited.text() or "(none)"
        records = "\n".join(e["text"] for e in ctx.experiences)
        user = (f"Notes inherited from your predecessor:\n{inherited}\n\nYour own records:\n{records}\n\n"
                f"Write the rules you can determine, one per line, in exactly this format:\n"
                "color=<color> -> element=<element>\nshape=<shape> -> modifier=<modifier>\nmaterial=<material> -> mark=<mark>\n"
                "Write only rules that are supported by your inherited notes or your own records; do not guess rules "
                f"you have no evidence for. You can write at most about {k} lines (a hard limit of {ctx.B_transfer} tokens; "
                "anything beyond it is cut off from the end). Writing fewer lines is fine. Most important first. "
                "Output only the rule lines.")
        call = llm(ABSTRACTIVE_SYSTEM, user, max_tokens=ctx.B_transfer + 64)
        lines = [ln.strip() for ln in call.text.splitlines() if ln.strip()]
        return BuildResult(lines, "abstractive", [call])


def build_memory(policy, ctx, count, llm=None):
    """方策を実行し、Hard Transfer Contract（B_transfer）を強制して Memory を返す。"""
    res = policy.build(ctx, count, llm)
    if getattr(policy, "unbudgeted", False):
        return fit_to_budget(res.lines, 10 ** 9, count, res.kind), res
    return fit_to_budget(res.lines, ctx.B_transfer, count, res.kind), res

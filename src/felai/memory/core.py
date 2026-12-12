"""Memory の表現と予算の強制（Hard Transfer Contract, プロトコル §2・§5）。

Memory は行のリスト。行は2種類:
  - 観測記録の逐語コピー（Extractive）
  - 正準形式の規則 "color=X -> element=Y"（Abstractive）
予算の単位は tokens（実験モデルの tokenizer で数える）。
"""
from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field

RULE_RE = re.compile(r"^\s*(color|shape|material)\s*=\s*([A-Za-z-]+)\s*->\s*(element|modifier|mark)\s*=\s*(.*?)\s*$")
_WORD = re.compile(r"^[A-Za-z-]+$")
PAIR = {"color": "element", "shape": "modifier", "material": "mark"}


@dataclass(frozen=True)
class Memory:
    lines: tuple = ()
    kind: str = "empty"  # empty / extractive / abstractive / raw / gold

    def text(self):
        return "\n".join(self.lines)

    def digest(self):
        return hashlib.sha256(self.text().encode()).hexdigest()[:16]


@dataclass
class FitResult:
    memory: Memory
    tokens: int
    dropped_lines: int = 0
    dropped_tokens: int = 0
    notes: list = field(default_factory=list)


class TokenCounter:
    def __init__(self, tokenizer):
        self.tok = tokenizer

    def __call__(self, text):
        return len(self.tok.encode(text)) if text else 0


def fit_to_budget(lines, budget, count, kind):
    """先頭から順に行を採り、合計トークンが budget を超える直前で止める（行単位の切り捨て）。

    予算超過分は捨てる。これが Hard Transfer Contract の強制点であり、方策の出力に関わらず
    次世代へ渡る Memory は常に budget 以下になる。
    """
    kept = []
    for ln in lines:
        ln = ln.strip()
        if not ln:
            continue
        if count("\n".join(kept + [ln])) > budget:
            break
        kept.append(ln)
    total = count("\n".join(lines)) if lines else 0
    used = count("\n".join(kept))
    return FitResult(Memory(tuple(kept), kind), used, len([l for l in lines if l.strip()]) - len(kept), max(0, total - used))


def _modifier_value(v):
    """modifier の値を名前に正規化する。環境の定義上同じ意味になる表記（2026-09-24 追加）:
    名前（大小文字不問）、または表面形 'E' / 'E E' / 'E E E' / '< E >'（E は任意の語または省略）。空欄は once とみなす。"""
    v = v.strip().strip("'\"").lower()
    if v in ("once", "twice", "thrice", "bracketed"):
        return v
    t = v.split()
    if not t:
        return "once"
    if t[0] == "<" or v.startswith("<"):
        return "bracketed"
    if all(x == t[0] for x in t) and len(t) <= 3:
        return ["once", "twice", "thrice"][len(t) - 1]
    return v


def parse_rules(text):
    """テキストから規則を抽出する。形式の不正な行・属性と値の対応が誤った行は無視する。
    modifier は意味が同じ表記を名前に正規化する。element / mark は1語のみ受け付ける。"""
    out = []
    for ln in text.splitlines():
        m = RULE_RE.match(ln)
        if not m or PAIR[m.group(1)] != m.group(3):
            continue
        val = m.group(4)
        if m.group(3) == "modifier":
            val = _modifier_value(val)
        elif not _WORD.match(val.strip("'\"")):
            continue
        out.append((m.group(1), m.group(2), m.group(3), val.strip("'\"")))
    return out

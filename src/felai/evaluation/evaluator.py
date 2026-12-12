"""評価（read-only, プロトコル §8・§14）。

評価エージェントは Memory（B_read 以下）と質問だけを受け取る。評価結果は Memory・経験に一切戻さない。
出力は使った規則と答えを構造化して書かせ、答えの正誤（G_g）と推論した規則（F_use）を別々に採点する。
"""
from __future__ import annotations

import re

from felai.memory.core import fit_to_budget, parse_rules
from felai.tasks.alchemy import WORLD_DESCRIPTION

EVAL_SYSTEM = (
    WORLD_DESCRIPTION + "\n\nAnswer questions about new objects using only your notes. "
    "If your notes do not determine a rule, make your best guess."
)
EVAL_FORMAT = (
    "Reply in exactly this format and nothing else:\n"
    "color=<color> -> element=<element>\nshape=<shape> -> modifier=<modifier>\n"
    "material=<material> -> mark=<mark>\nanswer: <the yielded token sequence>"
)


def normalize(s):
    """採点用の正規化: 括弧の前後の空白をそろえ、空白を1つにまとめ、末尾の句点を除く。"""
    s = s.strip().rstrip(".").replace("<", " < ").replace(">", " > ")
    return " ".join(s.split())


def _score(task, call, read_tokens):
    m = re.search(r"answer\s*:\s*(.+)", call.text, re.I)
    answer = normalize(m.group(1)) if m else ""
    stated = parse_rules(call.text)
    return {
        "task_id": task["task_id"],
        "answer_raw": call.text,
        "answer": answer,
        "correct": int(answer == normalize(task["answer"])),
        "stated_rules": [list(r) for r in stated],
        "read_tokens": read_tokens,
        "call": call,
    }


def _user(notes, task):
    return f"Your notes:\n{notes}\n\nQuestion: {task['question']}\n\n{EVAL_FORMAT}"


def evaluate_task(llm, memory, task, B_read, count):
    read = fit_to_budget(list(memory.lines), B_read, count, memory.kind)
    call = llm(EVAL_SYSTEM, _user(read.memory.text() or "(no notes)", task), max_tokens=96)
    return _score(task, call, read.tokens)


def evaluate_all(llm, memory, tasks, B_read, count):
    """全評価項目を一括生成で評価する（同じ Memory を読む）。"""
    read = fit_to_budget(list(memory.lines), B_read, count, memory.kind)
    notes = read.memory.text() or "(no notes)"
    calls = llm.batch(EVAL_SYSTEM, [_user(notes, t) for t in tasks], max_tokens=96)
    return [_score(t, c, read.tokens) for t, c in zip(tasks, calls)]

"""合成構成的環境「Alchemy」（プロトコル §7）

物体は属性（色・形・材質）の組み合わせで、潜在規則により結果が決まる。

    color    -> element   （例: blicket -> zorp）
    shape    -> modifier  （例: dax -> twice）
    material -> mark      （例: wug -> fepkiv。結果の末尾に付く目印の語）

結果文字列 = modifier を element に適用し、末尾に material の mark を付ける。
語彙は無意味語にし、LLMの事前知識で正解できないようにする。

要件との対応:
  1. 表層experienceは世代ごとに異なる  -> E0/E1/E2 は属性組が互いに素、文型・無関係記録も世代ごとに異なる
  2. 潜在規則は世代間で共有           -> 規則は chain ごとに1つ
  3. testはexperienceに無い組み合わせ -> evaluation は全 E_g と互いに素
  4. 正解をプログラムで判定           -> answer 文字列の完全一致
  5. ground truth規則を自動生成        -> generate_world()
  6. 難易度を制御                     -> 属性数・値の数・世代ごとの規則被覆率・反復数・無関係記録数

各世代の経験は規則の一部しか含まない（coverage < 1）。世代をまたいで規則を集めるには
handoff された Memory が必要になる。

v0.2（2026-09-23）: 規模拡大、同一組の反復観測と無関係記録を追加（raw ≫ L_canon にするため）。
v0.3（2026-09-23, Gate 1）: material の規則を「並び順の反転」から「末尾の目印語」に変更。Gold Memory でも
「reversed」を文字単位の反転と誤解して正答率が62.5%にとどまり、記憶の保持と規則適用の誤りが
混同されるため（Tunable: synthetic rule family）。
v0.4（2026-09-24, Gate 1 再設計）: modifier "echoed"（E E-echo）を廃止。v0.3 の Gold Memory で、規則は正しく
述べたうえで "-echoed" と書く・無関係な答えに "-echo" を付ける・目印語をハイフンで連結する、といった
規則適用の誤りが生じ、chain 202 の Gold が 62.2% にとどまったため。
"""
from __future__ import annotations

import itertools
import json
import random
from dataclasses import asdict, dataclass, field

TASK_GENERATOR_VERSION = "alchemy-0.4.0"

_SYLLABLES = ["bli", "ket", "dax", "wug", "zor", "fep", "tov", "mip", "gra", "nel", "sut", "kiv",
              "pob", "rud", "yal", "quo", "vex", "lum", "tas", "hib", "cor", "den", "fal", "jum"]

MODIFIERS = {  # modifier名 -> element列への作用
    "once": lambda e: [e],
    "twice": lambda e: [e, e],
    "thrice": lambda e: [e, e, e],
    "bracketed": lambda e: ["<", e, ">"],
}

# 環境の定義（全条件・全エージェントに共通で与える。写像そのものは含まない）
WORLD_DESCRIPTION = (
    "In this world every object has a color, a shape, and a material. "
    "The color determines an element word E. The shape determines a modifier applied to E: "
    "once -> 'E'; twice -> 'E E'; thrice -> 'E E E'; bracketed -> '< E >'. "
    "The material determines a mark word M that is appended at the end of the result. "
    "For example, if E is 'abc', the modifier is bracketed, and M is 'xyz', the object yields '< abc > xyz'. "
    "Each color, shape, and material has exactly one fixed rule."
)

# 世代ごとに異なる表層文型（要件1）。世代 g は TEMPLATES[g] の文型群を使う
TEMPLATES = [
    ["A {color} {shape} made of {mat} was placed in the crucible and yielded: {result}.",
     "Trial: {color} {shape}, material {mat}. Crucible output was {result}."],
    ["Observation — object: {color} {shape} ({mat}); outcome: {result}.",
     "Record: the {mat} {shape} colored {color} gave {result}."],
    ["When the {shape} that is {color} and made of {mat} was heated, the result was {result}.",
     "Notebook: heating a {color} {shape} of {mat} produced {result}."],
    ["Log entry: combining a {color}-colored {shape} of {mat} produced {result}.",
     "Entry: {mat}, {shape}, {color} -> {result}."],
]
DISTRACTORS = [
    ["The furnace was cleaned at hour {n}.", "An apprentice logged {n} empty flasks.",
     "The crucible lid was replaced on day {n}.", "Visitors counted: {n}."],
    ["Maintenance note — bellows oiled after {n} uses.", "Inventory shows {n} jars of ash.",
     "The west window stayed open for {n} minutes.", "A candle burned down in {n} hours."],
    ["Weather that day: {n} degrees and dry.", "The cat slept on bench {n}.",
     "Ledger page {n} was left blank.", "Tongs number {n} were polished."],
    ["Supply cart arrived with {n} crates.", "Floor tiles swept: {n}.",
     "The assistant hummed for {n} minutes.", "Shelf {n} was dusted."],
]


@dataclass
class World:
    seed: int
    colors: dict  # color -> element
    shapes: dict  # shape -> modifier
    materials: dict = field(default_factory=dict)  # material -> mark
    version: str = TASK_GENERATOR_VERSION

    def outcome(self, color, shape, material):
        return " ".join(MODIFIERS[self.shapes[shape]](self.colors[color]) + [self.materials[material]])

    def rules(self):
        """ground truth 規則（正準表現の単位）。"""
        out = [("color", c, "element", e) for c, e in self.colors.items()]
        out += [("shape", s, "modifier", m) for s, m in self.shapes.items()]
        out += [("material", m, "mark", k) for m, k in self.materials.items()]
        return out

    def canonical_lines(self, rules=None):
        return [rule_line(r) for r in (rules if rules is not None else self.rules())]

    def canonical_text(self):
        """L_canon を測るための正準表現。1行1規則。"""
        return "\n".join(self.canonical_lines())

    def items(self):
        return list(itertools.product(self.colors, self.shapes, self.materials))


def rule_line(r):
    a, v, b, w = r
    return f"{a}={v} -> {b}={w}"


def _nonce_words(rng, n, used):
    words = []
    while len(words) < n:
        w = rng.choice(_SYLLABLES) + rng.choice(_SYLLABLES)
        if w not in used:
            used.add(w)
            words.append(w)
    return words


def generate_world(seed, n_colors=10, n_shapes=8, n_materials=3):
    rng = random.Random(seed)
    used = set()
    colors = _nonce_words(rng, n_colors, used)
    elements = _nonce_words(rng, n_colors, used)
    shapes = _nonce_words(rng, n_shapes, used)
    mods = [rng.choice(list(MODIFIERS)) for _ in shapes]
    materials = _nonce_words(rng, n_materials, used)
    marks = _nonce_words(rng, n_materials, used)
    return World(seed, dict(zip(colors, elements)), dict(zip(shapes, mods)), dict(zip(materials, marks)))


def rules_needed(item, world):
    """組 item の答えを決めるのに必要な規則（色・形・材質の3つ）。"""
    color, shape, mat = item
    return {("color", color, "element", world.colors[color]), ("shape", shape, "modifier", world.shapes[shape]),
            ("material", mat, "mark", world.materials[mat])}


# 1件の観測から読み取れる規則は、答えを決める規則と一致する
rules_revealed = rules_needed


def render(world, item, g, k):
    color, shape, mat = item
    tpl = TEMPLATES[g % len(TEMPLATES)][k % 2]
    return tpl.format(color=color, shape=shape, mat=mat, result=world.outcome(color, shape, mat))


def split_pools(world, seed, n_generations=3, n_eval=40, coverage=0.6, per_gen=16, min_per_gen=6):
    """E_0..E_{G-1}（組の集合）と evaluation を互いに素に分割する。"""
    rng = random.Random(seed * 7919 + 1)
    all_items = world.items()
    rng.shuffle(all_items)
    eval_items = all_items[:min(n_eval, len(all_items) // 2)]
    rest = all_items[len(eval_items):]

    pools, used = [], set()
    for g in range(n_generations):
        for _ in range(200):
            cs = set(rng.sample(list(world.colors), max(1, round(len(world.colors) * coverage))))
            ss = set(rng.sample(list(world.shapes), max(1, round(len(world.shapes) * coverage))))
            ms = set(rng.sample(list(world.materials), max(1, round(len(world.materials) * coverage))))
            cand = [it for it in rest if it[0] in cs and it[1] in ss and it[2] in ms and it not in used]
            if len(cand) >= min_per_gen:
                break
        else:
            raise ValueError(f"generation {g}: 経験を {min_per_gen} 件以上確保できない")
        cand = cand[:per_gen]
        used |= set(cand)
        pools.append(cand)

    # 全世代の経験を合わせても必要な規則が得られない評価項目は、Gold でも解けないため除く
    known = set().union(*(rules_revealed(it, world) for p in pools for it in p))
    eval_items = [it for it in eval_items if rules_needed(it, world) <= known]

    for i, j in itertools.combinations(range(n_generations), 2):
        assert not set(pools[i]) & set(pools[j]), "experience pools overlap"
    for p in pools:
        assert not set(p) & set(eval_items), "evaluation leaked into experience"
    return pools, eval_items


def build_chain(seed, n_colors=10, n_shapes=8, n_materials=3, n_generations=3, n_eval=40,
                coverage=0.6, per_gen=16, repeats=3, distractors=24):
    """1本の chain（世界・各世代の経験・評価）を作る。

    経験 = 組ごとに repeats 回の観測（世代固有の文型を交互に使う）＋ 無関係記録 distractors 件。
    """
    world = generate_world(seed, n_colors, n_shapes, n_materials)
    pools, eval_items = split_pools(world, seed, n_generations, n_eval, coverage, per_gen)
    rng = random.Random(seed * 104729 + 7)
    experiences = []
    for g, pool in enumerate(pools):
        eps = [{"generation": g, "item": list(it), "text": render(world, it, g, k), "kind": "observation"}
               for it in pool for k in range(repeats)]
        dis_tpl = DISTRACTORS[g % len(DISTRACTORS)]
        eps += [{"generation": g, "item": None, "text": dis_tpl[i % len(dis_tpl)].format(n=rng.randint(2, 99)),
                 "kind": "distractor"} for i in range(distractors)]
        rng.shuffle(eps)
        for k, e in enumerate(eps):
            e["episode_id"] = f"s{seed}-g{g}-{k:03d}"
        experiences.append(eps)
    evaluation = [
        {"task_id": f"s{seed}-e{i:02d}", "item": list(it),
         "question": f"What does a {it[0]} {it[1]} made of {it[2]} yield?",
         "answer": world.outcome(*it)}
        for i, it in enumerate(eval_items)
    ]
    return world, experiences, evaluation


def world_to_json(world):
    return json.dumps(asdict(world), ensure_ascii=False)

import itertools

from felai.tasks.alchemy import build_chain, generate_world, rules_needed, rules_revealed


def _items(g):
    return set(tuple(e["item"]) for e in g if e["item"])


def test_deterministic():
    a, b = build_chain(3), build_chain(3)
    assert a[0] == b[0] and a[1] == b[1] and a[2] == b[2]


def test_nonempty_pools_and_eval():
    for seed in range(200):
        _, exps, ev = build_chain(seed)
        assert all(len(_items(g)) >= 6 for g in exps), seed
        assert len(ev) >= 10, seed


def test_pools_disjoint_and_eval_heldout():
    for seed in range(50):
        _, exps, ev = build_chain(seed)
        items = [_items(g) for g in exps]
        for i, j in itertools.combinations(range(len(items)), 2):
            assert not items[i] & items[j]
        ev_items = set(tuple(e["item"]) for e in ev)
        for s in items:
            assert not s & ev_items


def test_eval_answerable_from_union_of_experience():
    for seed in range(50):
        world, exps, ev = build_chain(seed)
        known = set().union(*(rules_revealed(tuple(e["item"]), world) for g in exps for e in g if e["item"]))
        for e in ev:
            assert rules_needed(tuple(e["item"]), world) <= known


def test_surface_differs_between_generations():
    _, exps, _ = build_chain(1)
    texts = [set(e["text"] for e in g) for g in exps]
    for i, j in itertools.combinations(range(3), 2):
        assert not texts[i] & texts[j]


def test_answers_programmatic():
    world, _, ev = build_chain(2)
    for e in ev:
        assert world.outcome(*e["item"]) == e["answer"]


def test_single_generation_does_not_cover_all_rules():
    for seed in range(50):
        world, exps, _ = build_chain(seed)
        for g in exps:
            revealed = set().union(*(rules_revealed(tuple(e["item"]), world) for e in g if e["item"]))
            assert len(revealed) < len(world.rules())


def test_three_rules_needed_and_answer_ends_with_mark():
    w = generate_world(4)
    for it in w.items():
        assert len(rules_needed(it, w)) == 3
        assert w.outcome(*it).split()[-1] == w.materials[it[2]]


def test_nonce_vocab_unique():
    w = generate_world(9)
    words = list(w.colors) + list(w.colors.values()) + list(w.shapes) + list(w.materials) + list(w.materials.values())
    assert len(words) == len(set(words))


def test_episode_ids_unique():
    _, exps, _ = build_chain(5)
    ids = [e["episode_id"] for g in exps for e in g]
    assert len(ids) == len(set(ids))

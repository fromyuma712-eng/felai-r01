"""探索的（事前登録外）: 評価エージェントの thinking を有効にすると、逐語記録（Extractive）を使えるようになるか。
Reference Extractive（2×）の G2 Memory を chain 201 で作り、同じ評価を thinking 無効／有効で比べる。"""
import re, time
from mlx_lm import batch_generate
from felai.llm import LLM
from felai.tasks.alchemy import build_chain
from felai.policies.policies import ReferenceExtractive, ChildContext, build_memory
from felai.memory.core import Memory
from felai.evaluation.evaluator import EVAL_SYSTEM, EVAL_FORMAT, normalize

llm = LLM("mlx-community/Qwen3.5-9B-4bit", "8b2b98c00a6b4d291155e4890773ca8f769aee53")
w, ex, ev = build_chain(201)
t2i = {e["text"]: e["item"] for g in ex for e in g if e["item"]}
B = round(2 * llm.count(w.canonical_text()))
mem, pol = Memory(), ReferenceExtractive(w, t2i)
for g in range(3):
    fit, _ = build_memory(pol, ChildContext(g, mem, tuple(ex[g]), B), llm.count)
    mem = fit.memory
notes = mem.text()
for think in (False, True):
    prompts = []
    for t in ev:
        msgs = [{"role": "system", "content": EVAL_SYSTEM},
                {"role": "user", "content": f"Your notes:\n{notes}\n\nQuestion: {t['question']}\n\n{EVAL_FORMAT}"}]
        prompts.append(llm.tokenizer.encode(llm.tokenizer.apply_chat_template(
            msgs, add_generation_prompt=True, tokenize=False, enable_thinking=think)))
    t0 = time.perf_counter(); texts = []
    for i in range(0, len(prompts), 12):
        texts += batch_generate(llm.model, llm.tokenizer, prompts[i:i + 12], max_tokens=2048 if think else 96,
                                sampler=llm.sampler).texts
    dt = time.perf_counter() - t0
    correct, out_tok = 0, 0
    for t, txt in zip(ev, texts):
        out_tok += len(llm.tokenizer.encode(txt))
        body = txt.split("</think>")[-1]
        m = re.search(r"answer\s*:\s*(.+)", body, re.I)
        correct += int(bool(m) and normalize(m.group(1)) == normalize(t["answer"]))
    print(f"thinking={think}: G={correct/len(ev):.3f} ({correct}/{len(ev)})  出力 {out_tok/len(ev):.0f} tokens/問  {dt:.0f}s")

"""MLX による LLM 呼び出し（temperature=0、thinking 無効）と費用の記録。"""
from __future__ import annotations

import os
import time
from dataclasses import dataclass
from pathlib import Path

import mlx.core as mx
from huggingface_hub import snapshot_download
from mlx_lm import batch_generate, load, stream_generate
from mlx_lm.sample_utils import make_sampler

from felai.runlog.meta import prompt_hash


@dataclass
class Call:
    text: str
    prompt_tokens: int
    output_tokens: int
    prefill_s: float
    generation_s: float
    total_s: float
    peak_GB: float
    prompt_hash: str


class LLM:
    def __init__(self, repo, revision=None, max_kv_size=None):
        self.repo = repo
        self.path = snapshot_download(repo, revision=revision)
        self.revision = os.path.basename(self.path)
        self.model, self.tokenizer = load(Path(self.path))
        self.sampler = make_sampler(temp=0.0)

    def count(self, text):
        return len(self.tokenizer.encode(text)) if text else 0

    def chat_prompt(self, system, user):
        msgs = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        kw = {"add_generation_prompt": True, "tokenize": False}
        try:
            return self.tokenizer.apply_chat_template(msgs, enable_thinking=False, **kw)
        except TypeError:
            return self.tokenizer.apply_chat_template(msgs, **kw)

    def __call__(self, system, user, max_tokens):
        prompt = self.chat_prompt(system, user)
        mx.reset_peak_memory()
        t0 = time.perf_counter()
        t_first = None
        out, last = [], None
        for r in stream_generate(self.model, self.tokenizer, prompt, max_tokens=max_tokens, sampler=self.sampler):
            if t_first is None:
                t_first = time.perf_counter()
            out.append(r.text)
            last = r
        t1 = time.perf_counter()
        return Call("".join(out), last.prompt_tokens, last.generation_tokens,
                    round((t_first or t1) - t0, 3), round(t1 - (t_first or t1), 3), round(t1 - t0, 3),
                    round(mx.get_peak_memory() / 1e9, 3), prompt_hash(prompt))


    def batch(self, system, users, max_tokens, chunk=16):
        """同じ system の複数質問を一括生成する（逐次生成と出力が一致することを 2026-09-23 に16件で確認）。
        時間とメモリはバッチ単位で測り、各 Call には均等割りの時間を入れる。"""
        calls = []
        for i in range(0, len(users), chunk):
            part = users[i:i + chunk]
            prompts = [self.tokenizer.encode(self.chat_prompt(system, u)) for u in part]
            mx.reset_peak_memory()
            t0 = time.perf_counter()
            br = batch_generate(self.model, self.tokenizer, prompts, max_tokens=max_tokens, sampler=self.sampler)
            dt = time.perf_counter() - t0
            st = br.stats
            for p, u, text in zip(prompts, part, br.texts):
                calls.append(Call(text, len(p), len(self.tokenizer.encode(text)),
                                  round(st.prompt_time / len(part), 3), round(st.generation_time / len(part), 3),
                                  round(dt / len(part), 3), round(st.peak_memory, 3), prompt_hash(system + u)))
        return calls


class FakeLLM:
    """テスト用。与えた関数で応答を作り、受け取ったプロンプトをすべて記録する（汚染検査に使う）。"""

    def __init__(self, respond, tokenizer=None):
        self.respond = respond
        self.prompts = []
        self.repo, self.revision = "fake", "fake"

    def count(self, text):
        return len(text.split()) if text else 0

    def __call__(self, system, user, max_tokens):
        self.prompts.append(system + "\n" + user)
        text = self.respond(system, user)
        return Call(text, self.count(system + user), self.count(text), 0.0, 0.0, 0.0, 0.0, prompt_hash(user))

    def batch(self, system, users, max_tokens, chunk=16):
        return [self(system, u, max_tokens) for u in users]

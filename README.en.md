# FELAI-R01 — Irreversible Memory Handoff under Hard Transfer Budgets

[![test](https://github.com/fromyuma712-eng/felai-r01/actions/workflows/test.yml/badge.svg)](https://github.com/fromyuma712-eng/felai-r01/actions/workflows/test.yml)
[![license: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
![python: 3.12+](https://img.shields.io/badge/python-3.12%2B-lightgrey.svg)

[日本語](README.md) | English

A small experiment on LLM agents that hand their experience down through generations while **the amount of memory they can pass on is strictly limited**. It measures what is worth writing down to raise the score (G) of the next generation. It ran on local 4-bit models (Qwen3.5-9B and Qwen3-14B, MLX).

**Result: No-Go.** The main hypothesis did not reach the preregistered bar (mean G of the LLM policy at least 0.10): 0.044 with Qwen3.5-9B and 0.076 with Qwen3-14B, at an exploratory scale. The preregistration, the decisions and the failed runs are kept in the repository.

## Running it

```bash
uv run pytest -q
uv run python -m felai.benchmark.stage0 --config configs/stage0.yaml
```

The tests use a synthetic environment and download no model. The documents under `papers/` are in Japanese. Start with `papers/STATUS.md`.

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md) and [SECURITY.md](SECURITY.md). Issues in English or Japanese are welcome.

## Use of AI

The original protocol came out of conversations with ChatGPT (OpenAI). Most of the implementation, runs and aggregation were done by Claude (Anthropic). The author set the question, the preregistered criteria and the Go/No-Go decision.

## License

[MIT](LICENSE)

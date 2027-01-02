# FELAI-R01 — Irreversible Memory Handoff under Hard Transfer Budgets

[![test](https://github.com/fromyuma712-eng/felai-r01/actions/workflows/test.yml/badge.svg)](https://github.com/fromyuma712-eng/felai-r01/actions/workflows/test.yml)
[![license: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
![python: 3.12+](https://img.shields.io/badge/python-3.12%2B-lightgrey.svg)

日本語 | [English](README.en.md)

LLM エージェントが世代を重ねて経験を引き継ぐとき、**転送できる記憶の量に厳しい上限がある**条件で、何を書き残せば次の世代の成績（G）が上がるかを測る小規模な実験。ローカルの 4bit 量子化モデル（Qwen3.5-9B・Qwen3-14B、MLX）で動かした。

**結果：事前登録した基準（LLM 方策の平均 G ≥ 0.10）に届かず、主仮説は No-Go**（Qwen3.5-9B 0.044／Qwen3-14B 0.076、探索的な規模）。否定的な結果も、事前登録・判断の経緯・失敗した実行（`runs/_superseded/`）とともに残している。

プロトコル: `papers/protocol_v0.1.md`（原案は ChatGPT〈OpenAI〉との対話で作成）
進捗と判断待ち事項: `papers/STATUS.md`

## 実行方法

```
uv run pytest -q                                              # 合成環境のテスト
uv run python -m felai.benchmark.stage0 --config configs/stage0.yaml   # Stage 0
uv run python -m felai.benchmark.summarize runs/stage0/*.jsonl         # Stage 0 集計
uv run python -m felai.tasks.measure_lcanon                   # L_canon 測定
```

## 構成

- `src/felai/tasks/alchemy.py` — 合成構成的環境（無意味語の属性→潜在規則、世代間で互いに素な経験、held-out 評価）
- `src/felai/benchmark/` — Stage 0 ベンチマーク
- `src/felai/runlog/meta.py` — 再現性メタデータ（§15）
- `papers/research_gap_matrix.csv`, `papers/gate0_research_gap.md` — Gate 0A/0B
- `results/` — 集計結果（`stage0_summary.csv`, `l_canon.json`）
- `data/researcher_archive/` — 研究者専用（git管理外。Agent runtime から参照させない）

## 文書の読み方

- 現状と判断待ち: `papers/STATUS.md`
- 各 Gate の結果: `papers/gate_report.md`
- 事前登録と変更履歴: `papers/preregistration.md`（基準を後から動かしていないことの記録）

## 貢献

不具合の報告と提案は [CONTRIBUTING.md](CONTRIBUTING.md)、脆弱性の報告は [SECURITY.md](SECURITY.md) を見てください。変更の経緯は [CHANGELOG.md](CHANGELOG.md) にあります。

## AI の使用について

研究の原案（プロトコル）は ChatGPT（OpenAI）との対話で作り、実装・実行・集計の大半は Claude（Anthropic）に任せた。作者は、問いの設定、事前登録の基準、Go／No-Go の判断を担った。

## 公開について

この公開リポジトリは、手元の作業用リポジトリから追跡ファイルを書き出して作った新しい履歴である（手元の履歴には端末内のパスが含まれていたため）。参照論文の本文の複製は除き、`papers/sources/README.md` に arXiv の番号だけを残した。

## ライセンス

MIT License（[LICENSE](LICENSE)）

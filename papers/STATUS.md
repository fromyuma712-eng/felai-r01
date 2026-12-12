# FELAI-R01 進捗（2026-09-26 更新）

**現状: Research 01A（Gate 0〜4, No-Go for primary）を `r01a-discovery` タグで固定。Research 01B を開始し、B1（検証器の効果の上限）を完了。**
B1 の結論: 検証が G を改善するのは 9B・0.5× のみ（ΔG +0.048, ΔH +0.262）で、記号的な値照合（V1b）で全量回収できる。Research 01 に Jev は入れない（`r01b_b1_results.md`）。
詳細は `papers/gate_report.md`、判断の経緯は `papers/preregistration.md` の変更履歴。

| 項目 | 状態 |
|---|---|
| Gate 0A/0B/0C/0D | 完了（0A は最近接5件を原文確認、0C はテスト20件） |
| Stage 0 | 完了（`results/stage0_summary.csv`） |
| Gate 1 | v0.3 不合格 → Alchemy v0.4 で合格 |
| Gate 2 | 合格（q_self = 0） |
| Gate 3 | 合格（Gold − No Memory = 0.946） |
| Gate 4 | 実行上は合格、Go 基準（LLM 方策の平均 G ≥ 0.10）未達: 9B 0.044 / 14B 0.076 |
| Gate 5 | 未実施（No-Go） |

## 主な知見（探索的な規模、各3 chain）

- Extractive は世代とともに保持（R）を増やすが、評価エージェントが逐語記録を使えず G は約0.1
- Abstractive は書いた規則をほぼ使えるが、保持が伸びず、予算が大きいほど捏造（F_mem）が増える
- 参照上限でも同じ構図（Ref Extractive: R 0.95 / G 0.12、Ref Abstractive: R 0.95 / G 0.94）

## 次の候補（Research 01B）

- B2: Extractive の推論計算量の配置（直接回答 / 規則抽出→回答 / 長い推論予算）
- B3: Abstractive の保持不足（経験にある規則を書き切れない理由）
- B1b: 継承規則の検証（V1 と V2 が分かれる唯一の状況）

## 既知の制約

- 電力（Wh）は取得不能（macmon は M6 非対応、powermetrics は sudo 必須）
- R（lme4）は未導入。主解析を行う段階で導入する
- ローカル git のみ（GitHub 未作成）

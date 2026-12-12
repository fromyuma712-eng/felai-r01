# Gate 0A / 0B — 暫定判定（2026-09-23）

## 判定

**Gate 0B: 暫定Go（条件付き）。** Go条件の4項目を同時に満たす既存研究は、調べた範囲（14件）では確認されなかった。

**Gate 0A: 最近接5件について通過（2026-09-23 追記）。** The Compaction Cliff・TrustMem・Colaco & Lahjouji・EvoMemBench・From History to State の5件は、原文PDF（`papers/sources/`）の該当箇所で確認し、`verification_level=full-text` に更新した。残り9件はHTML要約ベースのままとした（Go条件の判定を左右する近さではないため）。

原文で確認した要点:

- The Compaction Cliff: 予算は作業集合 |W|≤B のみ。外部ストレージ（TypeRetrieve で再取得）は予算に算入されない。→ archive 非算入・可逆
- TrustMem: 記憶遷移ごとに omission / corruption / hallucination を分けて測る（Go条件4は満たす）。逐次チャンク処理で過去チャンクは再参照しないが、世代設計・転送予算・構成的評価はない
- Colaco & Lahjouji: 可逆性（P-rev）を中心概念とし、繰り返し圧縮の影響はほとんど測られていないと明記
- EvoMemBench: 予算は文脈長（16K〜128K）で、Memory はその中で消費される
- 追加検索（世代間継承・後継エージェント）でも4条件を満たす研究は見つからなかった

## Go条件ごとの最近接研究

| Go条件 | 最も近い研究 | 満たさない点 |
|---|---|---|
| 1. Parent→Child raw access禁止 | EvoMemBench（後続episodeはmemoryのみ参照）、MemGym（policyは圧縮状態のみ）、Constant-Context（推論時に履歴なし） | 世代間handoffとして設計されていない |
| 2. transfer budget明示 | The Compaction Cliff（tokens、|W|≤B）、Constant-Context（|x_t|≤B_k） | 世代継承の予算ではなく作業集合・入力長の上限 |
| 3. latent-rule / held-out compositional | 該当なし（Constant-Contextの unseen variants が部分的） | 潜在規則をground truthとする合成環境は見当たらない |
| 4. retention / fabrication分離 | TrustMem（omission/corruption/hallucinationを遷移単位で測定） | transfer budget・世代・構成的汎化がない |

The Compaction Cliff は「繰り返しの不可逆圧縮で規則が失われる」点で最も近い。ただし、(a) 外部ストアから再取得できる、(b) 捏造を測っていない、(c) 構成的汎化を評価していない、の3点で Research 01 と異なる。Colaco & Lahjouji は「繰り返し圧縮の影響はほとんど測られていない」ことを文献上の空白として明記しており、Research 01 の動機付けに引用できる。

## 追加で位置付けが必要な系譜

- **Iterated learning / 文化伝達**（Kirby ほか、LLM版として Kouwenhoven et al. 2025）。「世代間の伝達で構造がどう変わるか」という問いの古典的な先行研究であり、Research 01 はこの系譜との違い（エージェントのメモリ方策・予算会計・捏造の分離）を明示する必要がある。本調査では原文未確認。
- DeMem（2605.10870）と Forget to Improve（2606.25115）は要旨しか確認できていない。

## 研究者が次に行うこと

1. 上表の14件のうち、少なくとも The Compaction Cliff・TrustMem・EvoMemBench・Constant-Context・Colaco & Lahjouji の5件は原文の該当節を精読し、CSVを修正する
2. Iterated learning 系の2〜3件を追加する
3. 追加検索: "generational" "lineage" "knowledge inheritance" "agent succession" "handoff" と memory の組み合わせ

## 出典

- [2607.08032](https://arxiv.org/abs/2607.08032) What to Keep, What to Forget
- [2608.22752](https://arxiv.org/abs/2608.22752) The Compaction Cliff
- [2601.02553](https://arxiv.org/abs/2601.02553) SimpleMem
- [2605.16045](https://arxiv.org/abs/2605.16045) RecMem
- [2606.25161](https://arxiv.org/abs/2606.25161) TrustMem
- [2609.03201](https://arxiv.org/abs/2609.03201) MemoryLACE
- [2605.18421](https://arxiv.org/abs/2605.18421) EvoMemBench
- [2605.20833](https://arxiv.org/abs/2605.20833) MemGym
- [2608.01739](https://arxiv.org/abs/2608.01739) CoEvo-Mem
- [2605.21768](https://arxiv.org/abs/2605.21768) Memory-R2
- [2605.05413](https://arxiv.org/abs/2605.05413) From History to State
- [2607.00233](https://arxiv.org/pdf/2607.00233) From Signals to Structure
- [2605.10870](https://arxiv.org/abs/2605.10870) Remember the Decision
- [2606.25115](https://arxiv.org/abs/2606.25115) Forget to Improve

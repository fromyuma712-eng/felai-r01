# FELAI Research 01 — 実験プロトコル v0.1

**Project:** Finite Evolutionary Local AI (FELAI)  
**Target:** Apple M6 Mac mini / 32GB Unified Memory  
**Purpose:** Claude等のAIエージェントが、この仕様に従ってMac上で実装・実験・解析できるようにする。

---

## 0. Claudeへの実行ルール

1. 本文で **Frozen** とした条件を勝手に変更しない。
2. Gate 0〜5を順番に通過し、Gate不合格なら本実験を開始しない。
3. 評価データ・評価結果をexperience DBやmemory DBへ書き戻さない。
4. Parentのraw experienceは研究者側では保存してよいが、Child Agentからは完全にアクセス不能にする。
5. 全runについてmodel revision、Git commit、seed、prompt hash、token数、所要時間、RAM、swap、可能なら電力を保存する。
6. 「良い結果」より、反証可能性・再現性・予算会計を優先する。

---

# 1. 研究質問

## 1.1 中心質問

> **ParentからChildへ渡せる状態量が厳しく制限され、ChildがParentのraw experienceへアクセスできない場合、不可逆なMemory handoff方策は世代をまたいで潜在構造をどの程度保持し、どの程度誤った構造を生成するか。**

英語題目:

> **Irreversible Memory Handoff under Hard Transfer Budgets: Retention, Fabrication, and Compositional Generalization across Agent Generations**

---

# 2. Hard Transfer Contract — Frozen

各世代のParentは、次世代Childへ最大 `B_transfer` tokens だけ状態を渡せる。

```text
Parent
├ raw experiences
├ episodic memory
├ logs
├ learned notes
└ semantic memory
        │
        │ irreversible handoff
        │ <= B_transfer
        ▼
Child
```

Childは禁止:

- Parent raw experiencesへのアクセス
- Parent full archiveへのアクセス
- 過去世代raw archiveへのアクセス
- Evaluation datasetへのアクセス

研究者側では監査・再現性のためraw dataを保存してよい。ただしAgent runtimeからは参照不能にする。

---

# 3. Research Questions / Hypotheses

## Primary RQ

固定された `B_transfer` と `B_read` の下で、Memory policyによって世代進行に伴う compositional generalization の劣化率は異なるか。

## Secondary RQ

- Memory-level fabricationは世代とともに増えるか。
- 正しいMemoryからのusage-level false inferenceは世代とともに増えるか。
- BudgetによりExtractive / Abstractiveの優劣は変化するか。
- Crossover budget `B*` は存在するか。
- Reference upper boundとの差から、表現形式とLLM能力を分離できるか。
- `C_build` を含む品質-コストPareto frontierはどうなるか。

方向は事前に決め打ちしない。

---

# 4. Policy 2×2 — Frozen

| | Extractive | Abstractive |
|---|---|---|
| **LLM** | LLM Extractive | LLM Abstractive |
| **Reference** | Reference Extractive | Reference Abstractive |

## LLM Extractive
既存experienceの部分集合を選ぶ。新しい規則を生成しない。

## LLM Abstractive
experienceから要約・規則・semantic memoryを生成する。高圧縮が可能だがfabricationリスクがある。

## Reference Extractive
Ground truthを用いて、予算内でground-truth rule coverageを最大化する参照選択器。万能最適解とは呼ばない。

## Reference Abstractive
Ground truth latent rulesを用いて、予算内で正しい規則表現を作るreference upper bound。

---

# 5. Budget Accounting — Frozen

## B_transfer
Parent → Childへ渡せる最大Memory量。単位はtokens。

## B_read
1 evaluation taskあたりAgentがMemoryから読める最大量。主実験中は固定する。

## C_build
Memory構築コスト。最低限記録:

- input tokens
- output tokens
- wall-clock seconds
- peak RAM
- swap
- 可能ならWh

`C_build` は全Policyで等化せず、共変量 / Pareto軸として測定・報告する。

---

# 6. Normalized Budget

情報理論上の `I*(Q)` を直接推定したとは主張しない。

## L_canon

Synthetic environmentのground truth latent rule集合をcanonical representationで記述したときのtoken長。

```text
L_canon = canonical rule representation token length
```

初期候補:

```text
B_transfer / L_canon ∈ {0.25, 0.5, 1, 2, 4}
```

Pilot後にfloor / ceilingを見て調整する。

---

# 7. Synthetic Compositional Environment — Frozen

主環境はprogrammatic evaluation可能なsynthetic environment。

要件:

1. 表層experienceは各世代で異なる。
2. 潜在規則は世代間で共有。
3. Testはexperienceに存在しない組み合わせ。
4. 正解をプログラムで判定可能。
5. Ground truth latent rulesを自動生成可能。
6. 難易度を制御可能。

## Experience pools

```text
E0 ∩ E1 = ∅
E1 ∩ E2 = ∅
E0 ∩ E2 = ∅
```

## Evaluation pool

```text
Evaluation ∩ E0 = ∅
Evaluation ∩ E1 = ∅
Evaluation ∩ E2 = ∅
```

評価結果はMemoryへ書き戻さない。

---

# 8. Generation Protocol — Frozen

```text
G0 -> G1 -> G2
```

各世代:

1. Parentから `B_transfer` 内のMemoryを受け取る。
2. Childが新規experience `E_g` を経験する。
3. 指定PolicyでMemoryを構築する。
4. 次世代用Memoryを `B_transfer` 内に収める。
5. Evaluationをread-onlyで実行する。
6. Evaluation結果はexperienceへ加えない。

---

# 9. Metrics — Frozen

## G_g — Compositional Generalization
Held-out combinationの正答率。Primary outcome。

## R_g — True Rule Retention

```text
R_g =
recoverable true rules /
total true rules
```

## F_mem_g — Memory-level Fabrication

```text
F_mem_g =
false rules asserted in memory /
all asserted rules
```

## F_use_g — Usage-level False Inference

```text
F_use_g =
incorrect inferred rules /
rule inference opportunities
```

Extractive policyでもbiased sample selectionにより非ゼロになりうる。

## Cost metrics

- C_build tokens
- build time
- inference time
- peak RAM
- swap
- Wh
- Wh / 1K output tokens

---

# 10. Primary Statistical Model

Binary correctnessについてGLMM:

```text
logit P(Correct)
=
β0
+ β1 Policy
+ β2 Generation
+ β3 Policy × Generation
+ β4 Budget
+ u_task
+ u_chain
```

Random effects:

```text
(1 | Task)
(1 | Chain)
```

Primary test:

```text
β3 = Policy × Generation
```

Generation primary coding:

```text
G0=0, G1=1, G2=2
```

Sensitivity analysisではGenerationをcategorical factorとして再解析する。

R_g / F_mem / F_useも別モデルで解析する。

---

# 11. Stability

主実験:

```text
temperature = 0
```

ただし決定性を保証するとは主張しない。

## q_self

同一条件を複数回実行し、

```text
q_self = P(run1 output != run2 output)
```

を測る。

q_selfはgo/no-go閾値ではなく、生成系の安定性・分散指標として扱う。

---

# 12. Gates — Frozen

## Gate 0A — Budget Audit
近接研究について原文確認:

- archive bytesはbudgetへ算入されたか
- C_buildは算入されたか
- B_store / B_read / build costは分離されたか

## Gate 0B — Research Gap Matrix
最低限:

- Colaco & Lahjouji 2026
- The Compaction Cliff
- SimpleMem
- RecMem
- TrustMem
- MemoryLACE
- EvoMemBench
- MemGym
- CoEvo-Mem
- Memory-R2
- constant-context skill learning系
- その他2026年近接研究

Matrix columns:

```text
Compression granularity
Budget definition
Archive included?
C_build included?
Reversibility
Repeated handoffs/compactions
Retained object
Held-out evaluation
Compositional generalization
Fabrication measured?
F_mem / F_use separated?
Statistical method
```

Go条件:
以下4条件を同時に満たす既存研究が確認されないこと。

1. Parent→Child raw access禁止
2. transfer budget明示
3. latent-rule / held-out compositional evaluation
4. retention / fabrication分離

## Gate 0C — Protocol Definition
ChildがParent raw dataへアクセスできないことをコード・directory・APIで保証する。

## Gate 0D — Falsifiability
事前に以下の結果を許容:

- Extractive優位
- Abstractive優位
- 差なし
- crossoverあり
- crossoverなし
- LLM / Reference gap大
- gap小
- fabrication増加
- fabrication安定

## Gate 1 — Budget Calibration
Synthetic environment構築 → `L_canon` 測定 → floor / ceiling確認 → B_transfer水準決定。

## Gate 2 — Stability
q_self、accuracy variance、paired CI、MDEを測定。

## Gate 3 — Memory Signal
比較:

1. No Memory
2. Full Raw Memory
3. Gold / Reference Memory
4. Reference Abstractive

目的: Memory自体がTask性能へ寄与するか確認。

## Gate 4 — Micro Pilot

```text
LLM Extractive
vs
LLM Abstractive
G0 -> G1
```

少数Budget / seedで実行し、

```text
G
R
F_mem
F_use
C_build
```

を確認。

## Gate 5 — Full Study
Gate 0〜4通過時のみ実行。

---

# 13. Stage 0 — M6 Benchmark

Research logicとは独立して実施。

候補:

- 8B〜10B Q4
- 14B級 Q4

各3回以上。

記録:

```text
Model
Revision
Quantization
Prompt tokens
Output tokens
Prefill tok/s
Generation tok/s
TTFT
Peak RAM
Swap
Wall time
Average power
Total Wh
Wh / 1K output tokens
Thermal state
```

Stage 0結果でmodel、task count、seed count、実行規模を調整する。

---

# 14. Contamination Prevention — Frozen

```text
TRAIN / EXPERIENCE
      ↓
MEMORY CONSTRUCTION
      ↓
HANDOFF
-------------------------
EVALUATION (READ ONLY)
-------------------------
```

Evaluation task/resultは、

- experience DB
- memory DB
- compression input
- next-generation state

へ入れない。

---

# 15. Reproducibility Metadata

各runで保存:

```text
run_id
timestamp
git_commit
model_repo
model_revision
mlx_version
mlx_lm_version
python_version
macOS_version
prompt_hash
task_generator_version
task_id
seed
temperature
generation
policy
B_transfer
B_read
L_canon
input_tokens
output_tokens
build_tokens
prefill_time
generation_time
total_time
accuracy
R_g
F_mem_g
F_use_g
G_g
energy_Wh
peak_RAM
swap
thermal_state
```

---

# 16. Recommended Project Structure

```text
FELAI-R01/
├── README.md
├── pyproject.toml
├── uv.lock
├── configs/
│   ├── stage0.yaml
│   ├── gate1.yaml
│   ├── gate2.yaml
│   ├── gate3.yaml
│   ├── gate4.yaml
│   └── full_study.yaml
├── src/
│   ├── tasks/
│   ├── policies/
│   ├── memory/
│   ├── evaluation/
│   ├── metrics/
│   ├── logging/
│   └── benchmark/
├── data/
│   ├── experience/
│   ├── evaluation/
│   └── researcher_archive/
├── runs/
├── results/
├── analysis/
├── logs/
└── papers/
```

`researcher_archive/` はAgent runtimeからアクセス不能にする。

---

# 17. Required Outputs

```text
results/run_level.parquet
results/task_level.parquet
results/generation_level.csv
results/policy_budget_summary.csv
results/cost_summary.csv
results/power_summary.csv

analysis/glmm_primary.R
analysis/glmm_sensitivity.R

analysis/fig_budget_utility.png
analysis/fig_generation_decay.png
analysis/fig_retention_fabrication.png
analysis/fig_cost_pareto.png

papers/research_gap_matrix.csv
papers/methods.md
papers/results_summary.md
```

---

# 18. Pareto Analysis

最低限:

```text
G_g vs C_build
```

必要に応じ:

```text
G_g vs Wh
G_g vs build tokens
G_g vs wall-clock time
```

---

# 19. Crossover Budget

`B*` の存在を仮定しない。

Research Question:

```text
Does B* exist?
```

存在した場合のみ定義する。

---

# 20. Stopping Rules

以下の場合は本実験を停止・再設計:

1. 既存研究がResearch 01の4条件をほぼ完全に満たす。
2. Gold MemoryでもNo Memoryを明確に上回らない。
3. 全条件ceiling。
4. 全条件floor。
5. q_self / varianceが大きすぎて必要差を識別できない。
6. Reference armsでもlatent structureを保持できない。
7. 実行時間がStage 0推定の2倍以上。
8. Budget accountingをPolicy間で比較可能にできない。
9. Evaluation contaminationが発生した。

失敗runも削除せず記録する。

---

# 21. Frozen Items

変更禁止:

- Research question
- hard transfer contract
- Parent raw-access prohibition
- G0/G1/G2 design
- E0/E1/E2 disjointness
- held-out compositional evaluation
- B_transfer / B_read / C_build separation
- Primary metric G_g
- R_g / F_mem / F_use
- 2×2 policy decomposition
- GLMM Policy × Generation
- evaluation read-only rule
- Gate 0→5 sequence

---

# 22. Tunable Items

Gate / Stage 0に応じて変更可能:

- base model
- 8B vs 14B
- exact B_transfer levels
- number of seeds
- task count
- B_read exact value
- synthetic rule family
- prompt wording
- logging implementation
- robustness arm

変更はconfigとGitで追跡する。

---

# 23. Claude Execution Sequence

```text
STEP 1
Research Gap Matrix作成

STEP 2
M6 Stage 0 benchmark実装・実行

STEP 3
Synthetic compositional environment実装

STEP 4
L_canon測定

STEP 5
Gate 1 budget calibration

STEP 6
Gate 2 q_self / variance / MDE

STEP 7
Gate 3 No / Full / Gold / Reference評価

STEP 8
4 Policy実装
- LLM Extractive
- LLM Abstractive
- Reference Extractive
- Reference Abstractive

STEP 9
Gate 4 micro pilot

STEP 10
Go / No-Go判定

STEP 11
Full study config生成

STEP 12
Full study実行

STEP 13
GLMM解析

STEP 14
Pareto解析

STEP 15
図表・Methods・Results出力
```

---

# 24. 最終原則

この研究の目的は、

> **良い結果を出すことではなく、有限な世代間継承条件でMemory representationがどのように壊れ、何を保持するかを反証可能な形で測ること**

である。

実装を簡略化しても、以下は崩さない。

```text
contamination prevention
budget accounting
hard transfer contract
reproducibility
paired evaluation
Policy × Generation analysis
```

---

# 25. 一文要約

> **親のraw experienceへアクセスできない有限継承環境で、LLMが経験を「選択して残す」場合と「抽象化して残す」場合について、世代をまたいだ構造保持・記憶捏造・誤推論・構成的汎化・構築コストをReference upper boundと比較しながら測定する。**

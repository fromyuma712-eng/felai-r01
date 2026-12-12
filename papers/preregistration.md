# 事前登録（Gate 0D）— 2026-09-23、Gate 1 以降のデータ取得前に記録

このファイルは Gate 1〜4 のデータを取る前に git に記録する。以後の変更は追記のみとし、変更理由と日時を書く。

## 1. 許容する結果（Gate 0D）

以下のいずれの結果も「失敗」ではなく報告対象とする: Extractive 優位 / Abstractive 優位 / 差なし / crossover あり / なし /
LLM–Reference gap 大 / 小 / fabrication 増加 / 安定。

## 2. 操作的定義（プロトコルに具体化が無い箇所）

- **環境**: Alchemy v0.4.0（2026-09-24 変更。色10・形8・材質3、規則21、世代あたり組16×観測3＋無関係記録24、coverage 0.6、評価最大40組）
- **評価に使う Memory**: 世代 g の評価は、その世代が次世代へ渡す Memory M_g（B_transfer 以下）だけを読む。E_g の raw は評価時に読ませない
- **B_read**: 4 × L_canon に固定（B_transfer の最大水準と同じ）。予算外の比較条件（Full Raw・Gold）には適用しない
- **B_transfer 水準**: {0.25, 0.5, 1, 2, 4} × L_canon（L_canon は chain ごとに実験モデルの tokenizer で数える）
- **予算の強制**: 方策の出力を先頭から行単位で採り、B_transfer を超える行以降を捨てる
- **LLM への容量の伝え方**: 両 LLM 方策に B_transfer（tokens）と、単位あたりの概算数（Extractive は記録数、Abstractive は行数 ≈ B/10）を伝える
- **R_g**: Memory から回収できる真の規則（正準形式の真の行 ＋ 逐語記録が明かす規則）/ 21
- **F_mem_g**: 正準形式で主張された偽の規則 / 主張された全規則（逐語記録は主張に数えない）
- **F_use_g**: 評価時、答えに必要かつ Memory から回収できる規則のうち、評価エージェントが誤って記述した割合
- **G_g**: 評価組の答えの完全一致率（括弧の前後の空白のみ正規化）
- **モデル**: 主解析は Qwen3.5-9B 4bit（mlx-community, revision 8b2b98c0）、thinking 無効、temperature 0。14B は頑健性の副条件
- **評価の生成方式**: 同一 Memory の評価質問は一括生成（逐次生成と出力一致を確認済み）

## 3. Gate 判定基準（数値は事前に固定）

| Gate | 合格条件 |
|---|---|
| 1 Budget Calibration | No Memory の G ≤ 0.10（floor）、Gold の G ≥ 0.85（ceiling）。Reference Abstractive の G が 0.25× で Gold の 90% 未満、かつ 4× で Gold の 80% 以上（予算水準が floor/ceiling に張り付かない） |
| 2 Stability | 同一条件の再実行で q_self を測る（閾値にはしない）。chain 間の G の分散から、主検定に必要な chain 数を概算する |
| 3 Memory Signal | Gold − No Memory ≥ 0.30。Reference Abstractive（4×）− No Memory ≥ 0.30 |
| 4 Micro Pilot | LLM 2方策 × 2予算 × G0→G1 で、全指標が計算でき、汚染検査が通り、所要時間が Stage 0 推定の2倍以内 |

不合格時は §20 の停止規則に従い、再設計の理由を本ファイルに追記する。

## 4. 主解析（Gate 5）

プロトコル §10 の GLMM（logit P(correct) ~ Policy × Generation + Budget + (1|Task) + (1|Chain)）。
Primary test は β3（Policy × Generation）。Generation は 0/1/2 の数値。感度分析で因子として再解析。R（lme4）で実行する。

## 変更履歴

- 2026-09-23: 初版（Alchemy v0.3.0 の決定後、Gate 1 のデータ取得前）
- 2026-09-24: **Gate 1 不合格 → 再設計（Alchemy v0.4.0）。** v0.3 の Gate 1/3 実行中、chain 202 の Gold が 62.2%（基準 0.85 未満）。
  誤答はすべて規則を正しく述べたうえでの規則適用の誤り（"-echoed" と書く、無関係な答えに "-echo" を付ける、目印語をハイフン連結）。
  modifier "echoed" を廃止した v0.4 で Gold / No Memory を4 chain（201–204, G0）で事前確認し、Gold = 1.000 / 0.892 / 0.943 / 1.000、
  No Memory = 0 を得た。v0.3 の途中データ（47 run）は削除せず `runs/_superseded/gate1_3_alchemy-0.3.0/` に保管。
  判定基準（§3）は変更しない。
- 2026-09-24: **Gate 1・2・3 合格、Gate 4 で LLM プロンプトの提示バイアスを発見 → 対称な修正（Tunable: prompt wording）。**
  - Gate 1/3（v0.4, chain 201–202）: No Memory 0.000、Gold 0.946、Ref Abstractive 0.25× は 0.000–0.025。
    Ref Abstractive 4× は G2 で 0.935（G0 は 0.230）。§3 は判定世代を定めていなかったため、全規則が観測可能になる G2 で判定した
    （データ取得後の解釈であることを明記する）。1×・2×・4× は Reference 方策では同一結果（既知の規則が 1× に収まるため予算が拘束しない）。
  - Gate 2（chain 203、同一条件2回）: 評価出力 210/210、Memory 6/6 が完全一致（q_self = 0）。
  - Gate 4（chain 204–206）: 全指標計算可・汚染なし・所要時間は推定内。ただし LLM Extractive は候補を先頭から順に選び、
    親の記録を先頭に置いたため G1 で親の記録だけが残った。LLM Abstractive は「約 k 行書ける」の表現で k（最大44）行を埋めようとし、
    2× で F_mem 0.8 超の捏造が生じた。いずれも方策ではなく提示の仕方に起因する。
  - 修正（両方策に対称）: 候補を内容由来の seed で並べ替え、番号を由来を示さない r000.. にする。容量は「最大で約 k（少なくてよい）」と伝える。
    各方策の目的（規則を保存する／根拠のある規則だけを書く）を明示する。調整に使った chain 204–206 とは別の chain で Gate 4 を再試験する。
- 2026-09-24: **Go/No-Go とモデル選択の規則（Gate 4c の結果を見る前に記録）。**
  - Gate 4c（修正後プロンプト、chain 207–209、G0→G1、0.5×・2×）を 9B と 14B（Qwen3-14B 4bit、Tunable: base model）の両方で実行する。
  - Full Study のモデルは、LLM 2方策の平均 G（全予算・全世代）が高い方とする。床効果が主検定の感度を失わせるため。
  - 両モデルとも LLM 方策の平均 G が 0.10 未満なら、Primary outcome（G）が床に張り付いているとみなし、主解析（GLMM）は
    設計どおりには実行しない（No-Go for primary）。その場合も R・F_mem・F_use（副次指標）の解析は報告対象とし、再設計の選択肢を記録する。
  - Go の場合、chain 数は Gate 4c の chain 間分散から、世代差の方策間差（ΔG）について検出力 0.8・α=0.05 で概算する（上限 30 chain）。
- 2026-09-24: **No-Go for primary（上記規則による）。** LLM 方策の平均 G は 9B 0.044、14B 0.076（閾値 0.10 未満）。Full Study は開始しない。
  - 指標の定義修正（データ取得後・G には影響しない）: modifier を表面形（"< >" 等）で書いた規則を名前に正規化、重複主張を1つに数える。
    保存済み Memory と評価出力から `felai.metrics.recompute` で再計算した。修正前は Abstractive の R を過小評価していた。
  - 探索的（事前登録外）: G_oracle（必要3規則がすべて Memory から回収できる評価組の割合）を追加。thinking 有効の評価は
    出力上限 2048 tokens に全問到達して結論不能（1問あたりの出力が約50倍）。

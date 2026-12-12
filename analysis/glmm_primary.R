# FELAI-R01 主解析（プロトコル §10、事前登録 §4）
# logit P(Correct) = β0 + β1 Policy + β2 Generation + β3 Policy×Generation + β4 Budget + (1|Task) + (1|Chain)
# 使い方: Rscript analysis/glmm_primary.R results/task_level.csv
suppressPackageStartupMessages(library(lme4))

args <- commandArgs(trailingOnly = TRUE)
d <- read.csv(if (length(args)) args[1] else "results/task_level.csv")
d <- subset(d, policy %in% c("llm_extractive", "llm_abstractive", "ref_extractive", "ref_abstractive"))
d$policy <- factor(d$policy)
d$task <- factor(d$task_id)
d$chain <- factor(d$chain_seed)
d$budget <- log2(d$budget_ratio)  # 0.25..4 -> -2..2

m <- glmer(correct ~ policy * generation + budget + (1 | task) + (1 | chain),
           data = d, family = binomial, control = glmerControl(optimizer = "bobyqa"))
print(summary(m))
m0 <- update(m, . ~ . - policy:generation)
print(anova(m0, m))  # β3（Policy×Generation）の尤度比検定

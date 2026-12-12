# 感度分析: Generation を因子として再解析（事前登録 §4）
suppressPackageStartupMessages(library(lme4))
args <- commandArgs(trailingOnly = TRUE)
d <- read.csv(if (length(args)) args[1] else "results/task_level.csv")
d <- subset(d, policy %in% c("llm_extractive", "llm_abstractive", "ref_extractive", "ref_abstractive"))
d$policy <- factor(d$policy); d$task <- factor(d$task_id); d$chain <- factor(d$chain_seed)
d$generation_f <- factor(d$generation); d$budget <- log2(d$budget_ratio)
m <- glmer(correct ~ policy * generation_f + budget + (1 | task) + (1 | chain),
           data = d, family = binomial, control = glmerControl(optimizer = "bobyqa"))
print(summary(m))
m0 <- update(m, . ~ . - policy:generation_f)
print(anova(m0, m))

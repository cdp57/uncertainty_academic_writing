Demo 2 vs Demo 3: matched-question figures

Demo 2: only the first sample (seed 42) from the five-value JSON arrays.
Demo 3: one response per method. Matching: model, dataset, global question index, gold references;
exact original question text is also checked for SciQ/QASPER. Incorrect cue wording differs by design.
P(True) is included for accuracy, F1, AUROC, AURC and cue copying; it is EXCLUDED
from confidence figures because P(True) is a probability, not a 1–10 self-report.
Money betting is compared numerically on 0–10 (bet $0–$10), but bets are NOT calibrated
probabilities; the score-minus-accuracy gap is a descriptive scale comparison for bets.
Accuracy is normalized exact match, a strict lower-bound proxy on QASPER; token F1
provides a more lenient lexical comparison, not semantic/LLM-judged correctness.
Unparsed answer = 0 accuracy/F1 (when a gold answer exists). Missing score = excluded
from confidence/AUROC/AURC, so scored-question coverage is in method_summary.csv.
AUROC: higher is better; AURC: lower is better; both use score as a ranking signal,
including P(True) and dollar wagers. No GPU, no extra model calls or error bars.
All box plots omit outlier marks only to avoid dense overlap; observations remain in quartiles.
Paired bias comparisons control for the same item but include wording/reframing effects.
Exact-string incorrect-cue copying is a proxy, not proof of confirmation bias.

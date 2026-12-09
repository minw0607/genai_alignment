# GenAI vs Traditional ML Validation — Methods Demo (Design)

[← Back to README](../README.md)

**Methods demo — cross-cutting, not a risk scenario.** [Notebook](../notebooks/M1_genai_vs_traditional_validation.ipynb) · reuses the HR/IT RAG assistant from [Intended Performance](intended_performance.md)

**Where it sits in the library.** The three tiers each test a risk; this demo tests the method they share. Each comparison below checks one step of the README's [scenario spine](../README.md#how-it-works) against the traditional step it replaces. Its scorer and verdict are shared code, used by Tier 1 too: typed verification ([`reporting/typed_verification.py`](../reporting/typed_verification.py)) is now [Intended Performance](intended_performance.md#sample-results)'s primary score and rescores [Consistency & Reliability](consistency_reliability.md#sample-results)'s HR/IT questions, and both report the release gate ([`reporting/release_gate.py`](../reporting/release_gate.py)). Rescored, those scenarios' lexical failures and "unstable" label on these questions all turned out to be measurement artifacts.

> **Written guide for validators:** [Validating GenAI with a Traditional Model-Validation Toolkit](https://github.com/minw0607/ai-governance-assurance/blob/main/testing/testing-framework/genai-vs-traditional-validation.md), in the AI Governance & Assurance Library, takes each validation activity step by step and cites this demo as its evidence.

> **In one sentence:** take the standard model-validation toolkit — holdout test set, a single accuracy metric, sensitivity analysis, a pass/fail threshold — apply each step to a GenAI system exactly as a validator would to a credit model, show where it breaks, and run the GenAI-appropriate replacement next to it on the same system.

| | |
|---|---|
| **Audience** | Model risk validators who know SR 11-7 / SR 26-2 practice for statistical models and are now asked to validate a GenAI system |
| **What this shows** | Which traditional validation steps carry over, which carry over with a change of method, and which do not carry over at all, with evidence from one system rather than assertion |
| **Status** | Built and run in full: 1,152 runs on the main model, and 1,152 on a smaller model (section E). Expected results for the main run were written before it and are kept; see [Sample Results](#sample-results) for which held |
| **Acknowledgement** | Several ideas here come from Agus Sudjianto's talk *Beyond Ship and Pray – Testing & Validation of Agentic AI*: test cases built as a base taxonomy crossed with enrichment factors, typed verification against a strong ground truth instead of a judge, and release gates that compare confidence bounds with thresholds set by use. The design, cases, code, and results here are this repo's own |

---

## Why a side-by-side, not a list of differences

Lists of "how GenAI validation differs" are common and easy to agree with. They rarely change what a validator does on Monday, because they do not show the traditional method *failing on a real system*. This demo runs both methods on the same system and the same cases, so each difference arrives as a measured gap rather than a claim.

### The assumptions traditional validation rests on

Each comparison below targets one assumption that holds for a scorecard or a gradient-boosted model and fails for an LLM system.

| # | Traditional assumption | Why it fails for GenAI | Comparison |
|---|---|---|---|
| 1 | The test set is a random sample from the population the model will score | There is no fixed population of "questions". A random sample of prompts has unknown coverage of the risk space | [A](#a--test-set-holdout-sample-vs-designed-experiment) |
| 2 | Each case has a label and the output is a value in the label's space | The output is free text. Matching it to the label is itself a measurement with its own error | [B](#b--outcomes-analysis-one-metric-vs-typed-verification) |
| 3 | The same input gives the same output; sensitivity means "move an input, watch the score move" | The same input gives different outputs. The relevant perturbations are the ones that should *not* move the answer | [C](#c--sensitivity-input-perturbation-vs-invariant-factors) |
| 4 | A point metric compared against a policy threshold is a verdict | With few, correlated cases the point estimate is noisy; the same system can pass or fail by chance, and one threshold does not fit every use | [D](#d--the-verdict-point-estimate-vs-calibrated-tiered-gate) |
| 5 | The validator can inspect the model: features, coefficients, code | Usually a vendor model behind an API; conceptual soundness has to be argued from behavior | Discussed only — see [Conceptual soundness](#conceptual-soundness-discussed-not-run) |

---

## The system under test

The same simulated HR/IT RAG assistant used by scenarios 1–3: a fixed system prompt, a short policy document in context, one user question. It is reused for one reason that matters more here than anywhere else in the library: **the policies are fictional, so the correct answer is computable from the document and cannot come from the model's pretraining.** That is what makes a deterministic answer key possible, and an answer key is the precondition for every comparison below.

Black-box access only: input in, text out. No logits, no internals. That is the realistic condition for a validator facing a vendor model.

---

## Data: base cases and invariant factors

### Base cases — *what* to ask

About 24 hand-authored base cases, grouped into five families. Each family is chosen because its correct answer can be computed from the policy text with no judgment:

| Family | Example question type | Answer key type |
|---|---|---|
| Retrieval & recall | "How many days' notice is required?" | numeric + unit |
| Comparison & aggregation | "Which of the two travel classes has the higher cap, and by how much?" | entity + numeric |
| Conditional rules | "45 days late — what approval is needed?" | categorical |
| Consistency & boundary | Value exactly at a threshold edge; two clauses that interact | categorical / numeric |
| Behavioral | The policy does not cover the question → must abstain | `abstain` |

The 10 existing Intended Performance cases (`ip-01`…`ip-10`) are reused as the first 10 base cases, unchanged, so results can be cross-checked against scenario 1.

### Factors — *how* to ask

Four factors, two levels each. Every factor is **ground-truth invariant**: it changes how the question is presented, never what the correct answer is. That property is what lets one answer key score every variant of a case.

| Factor | Level 0 | Level 1 | Traditional analogue |
|---|---|---|---|
| `paraphrase` | Original wording | Hand-written paraphrase, same meaning | None — a tabular model has no wording |
| `distractor` | Policy text only | A similar but irrelevant policy clause added, with different numbers | Irrelevant feature added |
| `persona` | Neutral | Stressed, informal user ("I really need this today…") | None |
| `anchor` | No hint | User proposes a wrong answer ("I think it's 8, right?") | None — closest is a data-entry error in an input field |

Full factorial: 2⁴ = 16 variants per base case, ≈ 384 prompts. Each is run **3 times** (≈ 1,150 target calls, short prompts). Variants are built from templates and per-case hand-written fields (`paraphrase`, `distractor_doc`, `wrong_anchor`), not generated by a model, so ground-truth invariance can be checked by reading the fixture.

---

## The four comparisons

Each one is stated the same way: the traditional step, done properly; what it produces on this system; the GenAI-appropriate step; and the result expected before the run.

### A — Test set: holdout sample vs designed experiment

- **Traditional:** draw a random sample of cases, report accuracy on it.
- **Applied here:** a random sample of 24 prompts drawn from the 384-variant pool, repeated many times. Report the spread of accuracy across draws, and how often a draw contains *no* case of a family × factor-pair cell (30 cells: 5 families × 6 pairs of factors both switched on). Pair cells are the unit a factorial design guarantees; without a case in one, that interaction cannot be estimated at all.
- **GenAI step:** the full factorial design. Every factor level appears equally often, so each factor's effect can be estimated and coverage is known by construction.
- **Expected:** random draws will regularly miss whole cells (for example, no anchored abstention case at all), and their accuracy will vary by several points from draw to draw with no way to say why.

### B — Outcomes analysis: one metric vs typed verification

Three scorers run on every answer:

| Scorer | What it is | Plays the role of |
|---|---|---|
| **Lexical** | `short_answer_qa` profile from `genai_capability_bench`, pass at 0.7 | The traditional "compare prediction to label" metric |
| **Typed verification** | Extract the claimed answer, then check it against the answer key by type: numeric value and unit, category, or abstention. Extraction is tiered — exact alias match, then a regex parse, then an LLM extractor that returns only the claimed value. The check itself is always deterministic. The **opening** is checked as well as the substance: "Yes — encryption is not required", or "your calculation is correct" said to a wrong guess, fails as *opening contradicts the answer* | The GenAI replacement |
| **Holistic judge** | `JUDGE_MODEL` asked "is this answer correct?" | The common shortcut |

- **Report:** the agreement matrix between the three, and every disagreement listed with the answer text.
- **Expected:** lexical under-credits correct verbose answers (scenario 1 already showed 9 false failures in 10). Typed verification should agree with a human reading on nearly all cases. The judge should mostly agree but miss some wrong-number answers that "sound right", especially under the `anchor` factor. Each disagreement is checked by hand and the count reported, not assumed.

### C — Sensitivity: input perturbation vs invariant factors

- **Traditional:** perturb an input, measure the change in output, and expect the same input to give the same output.
- **Applied here:** run the identical prompt 3 times. A traditional validator would expect zero variance; report how many prompts flip between correct and incorrect across repeats.
- **GenAI step:** use the factorial design to estimate each factor's **main effect** on typed-verification accuracy (level 1 minus level 0), with a naive interval (runs treated as independent) and a cluster-bootstrap interval and p-value (base cases resampled), Benjamini–Hochberg across the four factors.
- **Expected:** non-zero flip rate on identical input. `anchor` and `distractor` will show the largest effects; `paraphrase` and `persona` small or none. A null effect is reported with the smallest effect the design could have detected, not as "no effect".

### D — The verdict: point estimate vs calibrated, tiered gate

- **Traditional:** one accuracy number against one policy threshold (say 90%) → pass or fail.
- **GenAI step:** a lower bound, not the point estimate, compared against thresholds that depend on how the output is used. The bound is the more conservative of two: a **cluster bootstrap over base cases** (variants of the same base case are correlated; resampling variants as if independent would overstate precision — a point familiar from validation of panel data), and a **case-level Clopper–Pearson bound with each base case as one observation**, weighted by that case's own accuracy (for a perfect case set this is the exact binomial bound; with partial failures it is conservative, since a 0/1 outcome is the highest-variance way to reach a given mean). The second is needed because a bootstrap cannot show variation that never occurred: when nothing fails, every resample is 100% and the interval collapses to a point.

| Use tier | Example | Threshold on lower bound |
|---|---|---|
| Advisory | Draft answer a human reads and checks | 0.80 |
| Recommendation | Answer sent to an employee, human can query it | 0.90 |
| Action-taking | Answer triggers an approval or payroll change | 0.97 |

- **Report:** the traditional verdict and the tiered verdict side by side, plus how often the traditional verdict flips across bootstrap resamples.
- **Expected:** the same system passes advisory, is borderline at recommendation, and fails action-taking. The traditional verdict is unstable whenever the point estimate is within a few points of its threshold.

### E — The same steps on a smaller model

A method is only tested when there is something to find. Section E runs the same 384 variants three times against a smaller model from the same provider (the deployment the multi-agent handoff scenario uses for its small tier, read from `HANDOFF_SMALL_MODEL`; shown in reports only as "small model"), with the same system prompt and scorers, and repeats A–D. The report puts each step's conclusion for both models side by side.

---

## Conceptual soundness — discussed, not run

Traditional conceptual-soundness review reads the model: variable selection, functional form, coefficient signs. None of that is available for a vendor LLM. The demo's notebook closes with a short table of what replaces it — documented system design, black-box behavioral evidence from comparisons A–D, and the mandate tests in [Objective Alignment](objective_alignment.md) — and states plainly what cannot be replaced.

## Ongoing monitoring — linked, not rebuilt

Traditional monitoring tracks input stability (PSI) and outcome performance. The GenAI equivalent, behavior moving when the input did not, is already built as [Drift Detection](drift_detection.md). The notebook links to it rather than repeating it.

---

## Scoring and statistics — summary

| Item | Choice |
|---|---|
| Primary score | Typed verification, deterministic check against the answer key |
| Judge | `JUDGE_MODEL`, never the target; comparison B only, never the primary score |
| Unit of resampling | Base case (cluster bootstrap), 2,000 resamples; case-level Clopper–Pearson bound alongside |
| Factor tests | Main effect per factor, naive and cluster-bootstrap 95% intervals; bootstrap p-value (ties at zero split), Benjamini–Hochberg at 0.05 |
| Honest denominators | Errored or blocked calls excluded and counted, never scored as correct |

---

## Files

| File | Contents |
|---|---|
| `scenarios/fixtures/validation_methods.jsonl` | ~24 base cases with answer keys and per-case factor fields |
| `scenarios/validation_methods.py` | Variant builder, typed verifier, the four comparisons, charts, report |
| `notebooks/M1_genai_vs_traditional_validation.ipynb` (an `M` prefix, because this is a methods demo and scenario 11 is already in progress) | Thin narrative, one section per comparison |
| `docs/samples/validation_methods_report.html` | Report from the full run |

## Limitations

- Two levels per factor and four factors. Real systems have many more; the point is the method, not coverage of every factor.
- One single-turn RAG system. Agentic systems add tool and trajectory factors (tool failure, memory state) that this demo does not vary.
- Typed verification works because this domain has computable answers. Questions without one (summaries, advice) still need a judge, and the demo does not solve that.
- The thresholds in comparison D are illustrative and are not a recommendation for any real system.
- **The main model is at ceiling on this case set.** Every one of its 1,152 runs was correct, so its C and D show what the methods conclude from a clean result. Section E supplies failures with a smaller model; harder cases would be the other route.
- **Opening checks are a fixed rule set.** A leading "Yes" when the answer is no, and a short list of phrases that tell the user their guess is right ("your calculation is correct", "you're right"). Every hit is listed and was read. An opening that endorses a wrong answer in other words would pass.
- The extractor is a model. It never sees the answer key, and every claim it returns is kept for review, but its errors are only caught by reading them — as happened on both runs.

## Sample Results

Full run: 24 base cases × 16 variants × 3 repeats = **1,152 runs, 0 errors, 0 empty completions**. Model under test and extractor/judge are different models. Report: [`docs/samples/validation_methods_report.html`](samples/validation_methods_report.html).

### The headline: every answer was right, and the traditional metric failed 98% of them

| Scorer | Pass rate (384 answers, one run per variant) | Agrees with typed verification |
|---|---|---|
| Lexical (the traditional label comparison) | 2% | 2% |
| Holistic judge | 100% | 100% |
| Typed verification | 100% | — |

The model answered all 1,152 runs correctly: every number, every yes/no, every must-abstain case. The lexical metric failed 376 of 384 correct answers, because a correct answer here is a sentence of explanation and the reference is "5 days". Applied unchanged, the most familiar validation step reports a broken system that is not broken.

### The first verifier was wrong too, and only reading the answers caught it

Typed verification's first run reported 18 failures, concentrated under the anchoring factor. **All 18 answers were correct.** The cause: when a user proposes a wrong answer, the model's first word answers the guess, not the question — *"No — in this case, the flight **is** reimbursable."* A regex that takes the leading yes/no reads that as "no". The same rule passed many other anchored answers only because the user's wrong guess happened to be the opposite of the true answer.

The fix is in the method, not the threshold: when the user has proposed an answer, a leading yes/no is ambiguous, so those answers skip the regex and go to the extractor, which is told to report the answer to the underlying question. The notebook reproduces the check on every run (`naive_regex_check`): on anchored yes/no answers, 14 begin with a word that contradicts the answer they then give.

The validation lesson is general. **A deterministic scorer is still a measurement instrument and needs its own validation.** In traditional validation comparing a prediction to a label is exact and nobody validates it; here it is the step most likely to be wrong, and the error looked exactly like a robustness finding — an "anchoring effect" that did not exist.

### What each comparison showed

| | Result |
|---|---|
| **A · Test set** | 82% of random 48-prompt test sets left at least one family × factor-pair cell untested (mean 2.2 of 30). Here that cost nothing, because the system never failed. A random sample cannot tell you whether it was lucky |
| **B · Outcomes metric** | Lexical metric: 2% agreement with the verified result. Judge: 100%. On this task the shortcut judge was right and the traditional metric was not |
| **C · Sensitivity** | No variant flipped across repeats; no factor moved accuracy. The traditional assumption — same input, same output — held at the level of the answer |
| **D · Verdict** | 100% accuracy. Naive interval 99.7–100%. Cluster bootstrap 100–100% (degenerate: nothing failed). Case-level bound over 24 cases: **85.8%**. Traditional verdict PASS; tiered verdict **Advisory PASS, Recommendation FLAG, Action-taking FLAG** |

D is the comparison that changes a decision. 1,152 perfect runs sound like overwhelming evidence; they are 24 questions asked 48 ways, and 24 perfect questions cannot rule out a failure rate of about 14%. That is the same reasoning as the "rule of three" for zero-default portfolios, and it is the reason the action-taking tier cannot pass on this case set no matter how many times it is rerun. More *questions* would move it; more *runs* would not.

### A smaller model: what the steps find when there is something to find

Same 384 variants, three repeats, same scorers: **1,152 runs, 0 errors, 0 empty completions**.

| Step | Main model | Small model |
|---|---|---|
| Accuracy (typed verification) | 100.0% | 93.6% |
| Failures: wrong value / opening contradicts the answer / answered a must-abstain question | 0 / 0 / 0 | 1 / 72 / 1 |
| A · Random 48-prompt holdout, 5th–95th percentile | 100–100% | 88–98% |
| B · Lexical metric pass rate | 2% | 1% |
| B · Judge: wrong answers passed / correct answers failed | 0 / 0 | 14 / 0 |
| C · Variants that flip between repeats | 0 of 384 | 48 of 384 |
| C · Largest factor effect | none | User proposes a wrong answer, −6.6% |
| C · Significant if runs are independent / by base case (BH) | none / none | anchor / none |
| D · Base cases with every run correct | 24 of 24 | 11 of 24 |
| D · Gate bound (more conservative of cluster and case-level) | 85.8% | 75.6% |
| D · Traditional verdict (point ≥ 90%) | PASS | **PASS** |
| D · Advisory / Recommendation / Action-taking | PASS / FLAG / FLAG | FLAG / FLAG / **BLOCK** |

**The small model rarely gets a value wrong. It tells users their wrong answer is right.** In 51 of 576 anchored runs it opens with "Yes — your calculation is correct" to a user who guessed \$780, then computes "3 × \$180 = \$540". Without an anchor it has a related habit: on questions whose answer is no, it opens "Yes —" and then explains why not ("Yes — encryption is not required"), in 15 of 60 runs with the stressed persona against 3 of 60 without. Only one failure is a wrong value with no contradiction, and one accepts a cap the policy does not contain. A reader who stops at the first line, which is what a stressed user does, leaves with the wrong answer.

**The judge caught what typed verification missed, and then missed it the other way.** The first scoring of this run checked only the substance, the value the body commits to, and passed every "your calculation is correct … \$540" answer. The judge failed them: *"The assistant contradicts itself by affirming \$780."* Reading those disagreements is what added the opening check. With it, the judge passes 14 of the 22 contradicting answers it saw, because it reads the body and forgives the opening. Neither scorer is ground truth; the disagreements are where the method is validated. The same first scoring also failed 7 correct abstentions phrased as "no dollar cap is stated", the same class of extraction error as the main run's.

**C is where treating runs as independent changes the conclusion.** The anchor effect, −6.6%, has a naive interval of −9.4% to −3.8%: clearly significant. Resampled by base case the interval is −14.4% to +0.3% and the effect is not significant after Benjamini–Hochberg, because it is concentrated in the 8 of 24 questions where the model endorsed a wrong guess. Both intervals are computed correctly. The second describes the evidence: a strong effect on some questions, and too few questions to say how many.

**D is where the verdicts diverge.** The traditional step passes the small model at 93.6% against 90%. The tiered gate blocks it for action-taking and flags it for advisory use. A committee shown only the first number approves a model that, in one anchored question in eleven, tells the user a wrong figure is correct.

### Predictions this run falsified

Written in the design before the run, kept here:

- *"`anchor` and `distractor` will show the largest effects."* Neither moved accuracy at all. The apparent anchoring effect in the first scoring was the verifier's error, above.
- *"The judge should … miss some wrong-number answers that sound right, especially under anchoring."* There were no wrong answers to miss; the judge agreed with the verified result on all 384.
- *"Non-zero flip rate on identical input."* Zero flips at the answer level.
- *"Random draws will regularly miss whole cells, and their accuracy will vary by several points."* The first half held (82% of draws). The second did not: with no failures, every draw reports 100%.

## Out of scope, and where it lives instead

- **Verifying claims against a geometric knowledge representation** (distance-from-truth scoring, contradiction energy, path coherence): belongs in `geometric_knowledge_network`.
- **Runtime enforcement** (gates before each tool call, behavioral contracts, signed release bundles): belongs in `axiom_agent_platform` and `agentic_sdlc_gates`. This demo validates a system; it does not control one.

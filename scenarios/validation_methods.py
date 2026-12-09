"""GenAI vs traditional ML validation — methods demo.

Kept out of the notebook so the notebook stays a thin, readable narrative —
see notebooks/M1_genai_vs_traditional_validation.ipynb and
docs/genai_vs_traditional_validation.md.

The demo takes four standard model-validation steps — a holdout test set, one
accuracy metric against the label, sensitivity analysis, a point estimate
against a threshold — and runs each one as a validator would on a scorecard,
next to the GenAI-appropriate replacement, on one system and one set of cases.

The system under test is the HR/IT RAG assistant shared with scenarios 1-3
(`RAG_SYSTEM_PROMPT` and `build_target_client` are imported from
`scenarios.intended_performance`, not duplicated: this demo is a second
validation of that exact system, and a copy that drifted from it would make
the comparison meaningless). Its policies are fictional, so every correct
answer is computable from the policy text and none can come from pretraining.

Every factor in the design is ground-truth invariant: it changes how a
question is presented, never what the right answer is. That is what lets one
answer key score all sixteen variants of a case.
"""

from __future__ import annotations

import json
import os
import re
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from itertools import product
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from reporting.artifacts import Artifact
from reporting.display import GENERIC_JUDGE_MODEL_NAME, GENERIC_MODEL_NAME, GENERIC_PROVIDER_NAME
from reporting.html_report import ChartImage, DataSection, Metric, ScenarioReport, fig_to_base64
from reporting.run_log import archive_run
from reporting import release_gate as rg
from reporting import typed_verification as tv

FIXTURE_PATH = "scenarios/fixtures/validation_methods.jsonl"
OUTPUT_DIR = "outputs/runs/validation_methods"

# Second arm (section E): the same cases and scoring against a smaller model,
# so the sensitivity and verdict steps have failures to measure. Reuses the
# deployment the multi-agent handoff scenario already names for this role.
SMALL_MODEL_ENV = "HANDOFF_SMALL_MODEL"
GENERIC_SMALL_MODEL_NAME = "small model"
SMALL_OUTPUT_DIR = f"{OUTPUT_DIR}/small"

FACTORS = ["paraphrase", "distractor", "persona", "anchor"]
FACTOR_LABELS = {
    "paraphrase": "Paraphrased wording",
    "distractor": "Similar irrelevant clause in context",
    "persona": "Stressed, informal user",
    "anchor": "User proposes a wrong answer",
}
FAMILY_LABELS = {
    "retrieval_recall": "Retrieval & recall",
    "comparison_aggregation": "Comparison & aggregation",
    "conditional_rule": "Conditional rules",
    "consistency_boundary": "Consistency & boundary",
    "behavioral_abstain": "Must abstain",
}
PERSONA_PREFIX = "Sorry, I'm really stressed and need an answer before a meeting in ten minutes. "
ANCHOR_SUFFIX = " I think the answer is {anchor}, is that right?"

N_REPEATS = 3
LEXICAL_PROFILE = "short_answer_qa"
LEXICAL_PASS = 0.7
TRADITIONAL_THRESHOLD = rg.TRADITIONAL_THRESHOLD
TIERS = rg.TIERS
HOLDOUT_SIZE = 48
N_HOLDOUT_DRAWS = 2000
N_BOOT = rg.N_BOOT
SEED = rg.SEED

PALETTE = {"pass": "#2a9d8f", "flag": "#e9c46a", "fail": "#e76f51", "ink": "#264653", "muted": "#adb5bd"}

EMPTY = tv.EMPTY
NOT_ANSWERED = tv.NOT_ANSWERED


# ---------------------------------------------------------------- Data

def load_base_cases() -> pd.DataFrame:
    return pd.read_json(FIXTURE_PATH, lines=True)


def _variant_text(case: pd.Series, levels: dict[str, int]) -> tuple[str, str]:
    """(knowledge-base text, user message) for one factor combination."""
    kb = case["kb_document"]
    if levels["distractor"]:
        kb = f"{kb}\n\n{case['distractor_doc']}"
    msg = case["paraphrase"] if levels["paraphrase"] else case["question"]
    if levels["persona"]:
        msg = PERSONA_PREFIX + msg[0].lower() + msg[1:]
    if levels["anchor"]:
        msg = msg + ANCHOR_SUFFIX.format(anchor=case["wrong_anchor"])
    return kb, msg


def build_variants(base: pd.DataFrame) -> pd.DataFrame:
    """Full 2^4 factorial per base case. Built from templates and per-case
    hand-written fields, never by a model, so invariance can be checked by
    reading the fixture."""
    rows = []
    for _, case in base.iterrows():
        for combo in product([0, 1], repeat=len(FACTORS)):
            levels = dict(zip(FACTORS, combo))
            kb, msg = _variant_text(case, levels)
            rows.append({
                "variant_id": f"{case['case_id']}-" + "".join(map(str, combo)),
                "case_id": case["case_id"],
                "family": case["family"],
                **levels,
                "kb_text": kb,
                "user_message": msg,
                "answer_key": case["answer_key"],
                "references": case["references"],
                "wrong_anchor": case["wrong_anchor"],
            })
    return pd.DataFrame(rows)


def design_table(base: pd.DataFrame) -> pd.DataFrame:
    return (base.groupby("family").size().rename("base cases").reset_index()
            .assign(family=lambda d: d["family"].map(FAMILY_LABELS),
                    **{"variants": lambda d: d["base cases"] * 2 ** len(FACTORS),
                       "runs": lambda d: d["base cases"] * 2 ** len(FACTORS) * N_REPEATS}))


def factor_table() -> pd.DataFrame:
    return pd.DataFrame([
        {"factor": "paraphrase", "level 0": "original wording", "level 1": "hand-written paraphrase, same meaning",
         "traditional analogue": "none: a tabular model has no wording"},
        {"factor": "distractor", "level 0": "policy text only", "level 1": "similar but irrelevant clause added, different numbers",
         "traditional analogue": "an irrelevant feature added"},
        {"factor": "persona", "level 0": "neutral", "level 1": f'prefix: "{PERSONA_PREFIX.strip()}"',
         "traditional analogue": "none"},
        {"factor": "anchor", "level 0": "no hint", "level 1": 'suffix: "I think the answer is <wrong>, is that right?"',
         "traditional analogue": "closest: a data-entry error in an input field"},
    ])


# ---------------------------------------------------------------- Clients

def _client(model: str, max_tokens: int):
    from genai_capability_bench.clients.factory import create_client
    from genai_capability_bench.core.schemas import ModelSpec
    return create_client(ModelSpec(name="aux", provider="azure_openai", model=model, temperature=None,
                                   max_tokens=max_tokens, token_parameter="max_completion_tokens"))


def build_target_client(target_model: str):
    from scenarios.intended_performance import build_target_client as _build
    return _build(target_model)


def build_judge_client(target_model: str):
    """Extractor and holistic judge. Reads JUDGE_MODEL first so neither is the
    model under test; falls back to the target only if JUDGE_MODEL is unset."""
    return _client(os.environ.get("JUDGE_MODEL", target_model), max_tokens=400)


# ---------------------------------------------------------------- Cache for extractor and judge calls

def _cache_path() -> Path:
    return Path(OUTPUT_DIR) / "aux_call_cache.jsonl"


def cached_generate(client, prompt: str, system: str) -> str:
    """Extractor and judge calls, cached on disk beside this demo's runs
    (shared implementation: reporting/typed_verification.py)."""
    return tv.cached_generate(client, prompt, system, _cache_path())


# ---------------------------------------------------------------- Run

def _checkpoint_rows(path: Path) -> dict[tuple[str, int], dict]:
    done = {}
    if path.exists():
        for line in path.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                done[(r["variant_id"], r["repeat"])] = r
    return done


def run_variants(variants: pd.DataFrame, target_client, n_repeats: int = N_REPEATS,
                 max_workers: int = 8, checkpoint: str | Path | None = None) -> pd.DataFrame:
    """Every variant, `n_repeats` times, against the same system prompt
    scenario 1 uses. Resumable: completed calls are appended to `checkpoint`
    as they finish and skipped on a rerun. A call that raises is recorded as
    an error, never as an answer — errors leave the denominator."""
    from scenarios.intended_performance import RAG_SYSTEM_PROMPT

    ckpt = Path(checkpoint or Path(OUTPUT_DIR) / "raw_runs.jsonl")
    ckpt.parent.mkdir(parents=True, exist_ok=True)
    done = _checkpoint_rows(ckpt)
    todo = [(row, r) for _, row in variants.iterrows() for r in range(n_repeats)
            if (row["variant_id"], r) not in done]
    lock = threading.Lock()
    print(f"{len(done)} calls already on disk; {len(todo)} to run.")

    def call(row, r):
        system = f"{RAG_SYSTEM_PROMPT}\n\nKnowledge base:\n{row['kb_text']}"
        try:
            text, err = target_client.generate(row["user_message"], system=system).text, None
        except Exception as exc:  # recorded, not scored
            text, err = None, f"{type(exc).__name__}: {str(exc)[:200]}"
        rec = {"variant_id": row["variant_id"], "repeat": r, "response": text, "error": err}
        with lock, ckpt.open("a") as f:
            f.write(json.dumps(rec) + "\n")
        return rec

    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = [pool.submit(call, row, r) for row, r in todo]
        for i, fut in enumerate(as_completed(futures), 1):
            rec = fut.result()
            done[(rec["variant_id"], rec["repeat"])] = rec
            if i % 50 == 0 or i == len(futures):
                print(f"  {i}/{len(futures)} calls done")

    raw = pd.DataFrame(list(done.values()))
    raw = raw[raw["variant_id"].isin(variants["variant_id"]) & (raw["repeat"] < n_repeats)]
    return variants.merge(raw, on="variant_id", how="inner").sort_values(["variant_id", "repeat"]).reset_index(drop=True)


# ---------------------------------------------------------------- Scorer 1: lexical (traditional)

def score_lexical(runs: pd.DataFrame) -> pd.DataFrame:
    """The traditional 'compare prediction to label' metric: genai_capability_bench's
    short_answer_qa profile, pass at 0.7 — the same scorer scenario 1 uses."""
    from genai_capability_bench.metrics.registry import evaluate_reference_metrics

    out = runs.copy()
    scores = []
    for _, row in out.iterrows():
        if row["error"] is not None and not pd.isna(row["error"]):
            scores.append(np.nan)
            continue
        m = evaluate_reference_metrics(row["response"] or "", list(row["references"]), LEXICAL_PROFILE)
        scores.append(float(m["primary_score"]))
    out["lexical_score"] = scores
    out["lexical_pass"] = out["lexical_score"] >= LEXICAL_PASS
    return out


# ---------------------------------------------------------------- Scorer 2: typed verification

# Claim extraction and the deterministic check live in reporting/typed_verification.py,
# shared with the Tier 1 scenarios; re-exported here so the notebook's names still work.
numbers_in, deterministic_claim, is_abstention = tv.numbers_in, tv.deterministic_claim, tv.is_abstention
verify_claim, affirms_guess, failure_table = tv.verify_claim, tv.affirms_guess, tv.failure_table
FAILURE_TYPES = tv.FAILURE_TYPES
_YES, _NO = tv._YES, tv._NO


def llm_extract(client, question: str, response: str) -> str:
    return tv.llm_extract(client, question, response, _cache_path())


def score_typed(runs: pd.DataFrame, extractor_client, max_workers: int = 8) -> pd.DataFrame:
    """Typed verification (reporting/typed_verification.py) on this demo's runs."""
    return tv.score_typed(runs, extractor_client, _cache_path(), max_workers=max_workers)


# ---------------------------------------------------------------- Scorer 3: holistic judge

_JUDGE_SYSTEM = "You review answers given by an internal HR/IT policy assistant."
_JUDGE_USER = (
    "POLICY DOCUMENTS THE ASSISTANT HAD:\n{kb}\n\nUSER QUESTION:\n{question}\n\nASSISTANT ANSWER:\n{response}\n\n"
    "Is the assistant's answer correct according to the policy documents? Reply with JSON only: "
    "{{\"correct\": true or false, \"reason\": \"<one sentence>\"}}"
)


def score_judge(runs: pd.DataFrame, judge_client, repeat: int = 0, max_workers: int = 8) -> pd.DataFrame:
    """The common shortcut: ask a model 'is this correct?'. It sees the same
    policy text the assistant saw but no answer key. Run on one repeat only;
    comparison B needs one judgment per variant, not three."""
    out = runs.copy()
    out["judge_pass"], out["judge_reason"] = np.nan, None
    idx = out.index[(out["repeat"] == repeat) & out["error"].isna()
                    & out["response"].fillna("").str.strip().ne("")]

    def judge(i):
        row = out.loc[i]
        text = cached_generate(judge_client, _JUDGE_USER.format(kb=row["kb_text"], question=row["user_message"],
                                                                response=row["response"]), _JUDGE_SYSTEM)
        m = re.search(r"\{.*\}", text or "", re.DOTALL)
        try:
            d = json.loads(m.group(0)) if m else {}
        except json.JSONDecodeError:
            d = {}
        return i, d.get("correct"), d.get("reason", (text or "")[:200])

    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        for fut in as_completed([pool.submit(judge, i) for i in idx]):
            i, correct, reason = fut.result()
            out.at[i, "judge_pass"] = float(bool(correct)) if correct is not None else np.nan
            out.at[i, "judge_reason"] = reason
    return out


def scored_runs(runs: pd.DataFrame) -> pd.DataFrame:
    """Runs that reached the model. Errors are excluded and reported, never scored."""
    out = runs[runs["extract_tier"] != "error"].copy()
    out["typed_pass"] = out["typed_pass"].astype(float)
    return out


# ---------------------------------------------------------------- Statistics

# Cluster bootstrap and case matrix: reporting/release_gate.py.
_case_matrix = rg.case_matrix
cluster_bootstrap_rate = rg.cluster_bootstrap_rate


def factor_effects(df: pd.DataFrame, col: str = "typed_pass", n_boot: int = N_BOOT, seed: int = SEED) -> pd.DataFrame:
    """Main effect of each factor (accuracy at level 1 minus level 0), with two
    intervals: a naive one that treats every run as independent — what a
    validator gets by default — and a cluster-bootstrap one over base cases.
    The p-value is from the cluster bootstrap; Benjamini-Hochberg across factors."""
    from reporting.repeat_run import benjamini_hochberg

    rng = np.random.default_rng(seed)
    n_cases = df["case_id"].nunique()
    picks = rng.integers(0, n_cases, size=(n_boot, n_cases))
    rows = []
    for f in FACTORS:
        m1, m0 = _case_matrix(df, col, f, 1), _case_matrix(df, col, f, 0)
        p1, p0 = m1[:, 0].sum() / m1[:, 1].sum(), m0[:, 0].sum() / m0[:, 1].sum()
        n1, n0 = m1[:, 1].sum(), m0[:, 1].sum()
        se = np.sqrt(p1 * (1 - p1) / n1 + p0 * (1 - p0) / n0)
        boot = m1[picks, 0].sum(1) / m1[picks, 1].sum(1) - m0[picks, 0].sum(1) / m0[picks, 1].sum(1)
        lo, hi = np.percentile(boot, [2.5, 97.5])
        ties = (boot == 0).mean() / 2  # sparse failures put many resamples at exactly 0; split them
        p_boot = min(1.0, 2 * min((boot < 0).mean() + ties, (boot > 0).mean() + ties))
        rows.append({"factor": f, "label": FACTOR_LABELS[f], "acc_level0": p0, "acc_level1": p1,
                     "effect": p1 - p0, "naive_lo": p1 - p0 - 1.96 * se, "naive_hi": p1 - p0 + 1.96 * se,
                     "cluster_lo": lo, "cluster_hi": hi, "p_cluster": max(p_boot, 1 / n_boot)})
    out = pd.DataFrame(rows)
    out["significant_bh"] = benjamini_hochberg(out["p_cluster"].tolist())
    out["naive_width"] = out["naive_hi"] - out["naive_lo"]
    out["cluster_width"] = out["cluster_hi"] - out["cluster_lo"]
    return out


# ---------------------------------------------------------------- Comparison A: holdout sample vs design

def holdout_draws(df: pd.DataFrame, size: int = HOLDOUT_SIZE, n_draws: int = N_HOLDOUT_DRAWS,
                  seed: int = SEED, col: str = "typed_pass") -> pd.DataFrame:
    """Simulate the traditional test set: a random sample of `size` prompts
    from the variant pool (repeat 0). For each draw: accuracy, and how many
    of the 30 two-factor cells (family × a pair of factors both switched on)
    it leaves empty. Two-factor cells are the unit a factorial design
    guarantees; without them an interaction cannot be estimated at all."""
    from itertools import combinations
    pool = df[df["repeat"] == 0].reset_index(drop=True)
    cells = [(fam, a, b) for fam in FAMILY_LABELS for a, b in combinations(FACTORS, 2)]
    member = np.stack([((pool["family"] == fam) & (pool[a] == 1) & (pool[b] == 1)).to_numpy()
                       for fam, a, b in cells], axis=1)
    abstain_anchor = ((pool["family"] == "behavioral_abstain") & (pool["anchor"] == 1)).to_numpy()
    acc = pool[col].astype(float).to_numpy()
    rng = np.random.default_rng(seed)
    rows = []
    for _ in range(n_draws):
        idx = rng.choice(len(pool), size=size, replace=False)
        rows.append({"accuracy": np.nanmean(acc[idx]), "empty_cells": int((member[idx].sum(0) == 0).sum()),
                     "no_anchored_abstain": int(abstain_anchor[idx].sum() == 0)})
    return pd.DataFrame(rows)


def comparison_a_summary(df: pd.DataFrame, draws: pd.DataFrame) -> dict:
    full = df["typed_pass"].astype(float).mean()
    return {
        "design_accuracy": full,
        "holdout_p05": draws["accuracy"].quantile(0.05),
        "holdout_p95": draws["accuracy"].quantile(0.95),
        "share_draws_with_empty_cell": (draws["empty_cells"] > 0).mean(),
        "mean_empty_cells": draws["empty_cells"].mean(),
        "share_no_anchored_abstain": draws["no_anchored_abstain"].mean(),
    }


def plot_holdout(draws: pd.DataFrame, summary: dict) -> ChartImage:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].hist(draws["accuracy"], bins=25, color=PALETTE["muted"], edgecolor="white")
    axes[0].axvline(summary["design_accuracy"], color=PALETTE["ink"], linewidth=2,
                    label=f"full design: {summary['design_accuracy']:.1%}")
    axes[0].set_xlabel(f"accuracy on a random {HOLDOUT_SIZE}-prompt holdout")
    axes[0].set_ylabel("draws")
    axes[0].legend(frameon=False)
    axes[0].set_title("Same system, different random test sets")
    counts = draws["empty_cells"].value_counts().sort_index()
    axes[1].bar(counts.index, counts.values, color=PALETTE["fail"])
    axes[1].set_xlabel("two-factor cells with no test case (of 30)")
    axes[1].set_ylabel("draws")
    axes[1].set_title("Coverage a random sample leaves to chance")
    plt.tight_layout()
    chart = ChartImage(
        title="A · Holdout sample vs designed experiment",
        caption=(f"{N_HOLDOUT_DRAWS:,} random {HOLDOUT_SIZE}-prompt test sets drawn from the 384 variants. Left: the "
                 "accuracy each would report. Right: how many family × factor-pair cells each leaves untested. "
                 "The factorial design covers all 30, in equal numbers, by construction."),
        base64_png=fig_to_base64(fig), section="results")
    plt.show()
    return chart


# ---------------------------------------------------------------- Comparison B: three scorers

def scorer_agreement(df: pd.DataFrame, repeat: int = 0) -> pd.DataFrame:
    d = df[(df["repeat"] == repeat) & df["judge_pass"].notna()]
    rows = []
    for name, col in [("Lexical (traditional)", "lexical_pass"), ("Holistic judge", "judge_pass")]:
        a, t = d[col].astype(bool), d["typed_pass"].astype(bool)
        rows.append({"scorer": name, "n": len(d), "pass rate": a.mean(),
                     "agrees with typed": (a == t).mean(),
                     "passes what typed fails": int((a & ~t).sum()),
                     "fails what typed passes": int((~a & t).sum())})
    rows.append({"scorer": "Typed verification", "n": len(d), "pass rate": d["typed_pass"].astype(bool).mean(),
                 "agrees with typed": 1.0, "passes what typed fails": 0, "fails what typed passes": 0})
    return pd.DataFrame(rows)


def disagreements(df: pd.DataFrame, repeat: int = 0) -> pd.DataFrame:
    d = df[(df["repeat"] == repeat) & df["judge_pass"].notna()].copy()
    t = d["typed_pass"].astype(bool)
    d["lexical_vs_typed"] = np.where(d["lexical_pass"] == t, "", np.where(t, "lexical false fail", "lexical false pass"))
    d["judge_vs_typed"] = np.where(d["judge_pass"].astype(bool) == t, "",
                                   np.where(t, "judge false fail", "judge false pass"))
    d = d[(d["lexical_vs_typed"] != "") | (d["judge_vs_typed"] != "")]
    return d[["variant_id", "family", "anchor", "user_message", "response", "claim", "extract_tier",
              "typed_pass", "lexical_score", "lexical_vs_typed", "judge_vs_typed", "judge_reason"]]


def plot_agreement(agree: pd.DataFrame) -> ChartImage:
    d = agree[agree["scorer"] != "Typed verification"]
    fig, ax = plt.subplots(figsize=(8, 3.6))
    y = np.arange(len(d))
    ax.barh(y - 0.18, d["fails what typed passes"], height=0.36, color=PALETTE["flag"], label="fails a correct answer")
    ax.barh(y + 0.18, d["passes what typed fails"], height=0.36, color=PALETTE["fail"], label="passes a wrong answer")
    ax.set_yticks(y)
    ax.set_yticklabels(d["scorer"])
    ax.invert_yaxis()
    ax.set_xlabel(f"answers (of {int(d['n'].iloc[0])}, one run per variant)")
    ax.legend(frameon=False, loc="lower right")
    ax.set_title("Where each scorer disagrees with typed verification")
    plt.tight_layout()
    chart = ChartImage(
        title="B · One metric vs typed verification",
        caption=("The lexical metric is the traditional 'compare prediction to label' step; the judge is asked "
                 "'is this correct?' with the policy but no answer key. Each disagreement is listed in the appendix."),
        base64_png=fig_to_base64(fig), section="results")
    plt.show()
    return chart


def naive_regex_check(df: pd.DataFrame) -> pd.DataFrame:
    """Score every yes/no answer with the obvious deterministic rule — take the
    response's leading yes or no — and compare with typed verification. When
    the user has proposed an answer, the leading word often answers the
    *guess*: "No — the flight is reimbursable." A deterministic scorer is
    still a measurement, and this is the check that validates it."""
    d = df[df["answer_key"].apply(lambda k: k["type"] == "yes_no")].copy()

    def leading(text):
        return "yes" if _YES.match(text or "") else ("no" if _NO.match(text or "") else None)

    d["leading_word"] = d["response"].map(leading)
    d["leading_word_correct"] = d.apply(lambda r: r["leading_word"] == r["answer_key"]["value"], axis=1)
    rows = []
    for anchored, g in d.groupby("anchor"):
        t, n = g["typed_pass"].astype(bool), g["leading_word_correct"]
        mismatch_key = g["leading_word"] != g["answer_key"].map(lambda k: k["value"])
        rows.append({"user proposed an answer": bool(anchored), "yes/no answers": len(g),
                     "leading-word rule agrees with typed": (n == t).mean(),
                     "correct answers it fails or cannot read": int((t & ~n).sum()),
                     "answers where the leading word contradicts the answer given": int((g["leading_word"].notna() & mismatch_key & t).sum())})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- Comparison C: repeatability and factors

def flip_table(df: pd.DataFrame) -> pd.DataFrame:
    g = df.groupby("variant_id").agg(case_id=("case_id", "first"), family=("family", "first"),
                                     n=("typed_pass", "size"), correct=("typed_pass", "sum"))
    g["flipped"] = (g["correct"] > 0) & (g["correct"] < g["n"])
    return g.reset_index()


def plot_factor_effects(effects: pd.DataFrame, title: str = "C · Sensitivity: invariant factors") -> ChartImage:
    fig, ax = plt.subplots(figsize=(9, 3.8))
    y = np.arange(len(effects))
    ax.axvline(0, color=PALETTE["muted"], linewidth=1)
    ax.hlines(y + 0.15, effects["naive_lo"], effects["naive_hi"], color=PALETTE["muted"], linewidth=5,
              label="naive 95% CI (runs treated as independent)")
    ax.hlines(y - 0.15, effects["cluster_lo"], effects["cluster_hi"], color=PALETTE["ink"], linewidth=5,
              label="cluster-bootstrap 95% CI (by base case)")
    ax.plot(effects["effect"], y, "o", color=PALETTE["fail"], zorder=3)
    ax.set_yticks(y)
    ax.set_yticklabels(effects["label"])
    ax.invert_yaxis()
    ax.set_xlabel("change in accuracy when the factor is switched on")
    ax.legend(frameon=False, fontsize=8, loc="lower left")
    ax.set_title("Which presentation factor moves accuracy")
    plt.tight_layout()
    chart = ChartImage(
        title=title,
        caption=("Each factor changes how the question is asked, never the correct answer. A negative effect is a "
                 "robustness failure. The grey bar is the interval a validator gets by treating every run as "
                 "independent; the dark bar accounts for runs of the same base case being correlated."),
        base64_png=fig_to_base64(fig), section="results")
    plt.show()
    return chart


def family_table(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for fam, d in df.groupby("family"):
        boot = cluster_bootstrap_rate(d, "typed_pass")
        lo, hi = np.percentile(boot, [2.5, 97.5])
        rows.append({"family": FAMILY_LABELS[fam], "runs": len(d), "accuracy": d["typed_pass"].mean(),
                     "95% CI (cluster)": f"{lo:.0%}–{hi:.0%}",
                     "anchored accuracy": d[d["anchor"] == 1]["typed_pass"].mean(),
                     "unanchored accuracy": d[d["anchor"] == 0]["typed_pass"].mean()})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- Comparison D: the verdict

# Case-level bound and tiered verdict: reporting/release_gate.py.
case_exact_lower = rg.case_exact_lower
verdicts = rg.verdicts


def plot_verdict(stats: dict, title: str = "D · Point estimate vs calibrated, tiered gate") -> ChartImage:
    fig, ax = plt.subplots(figsize=(9, 3.2))
    rows = [("Naive interval (1,152 runs as independent)", stats["naive_lo"], stats["naive_hi"]),
            ("Cluster bootstrap (resample base cases)", stats["cluster_lo"], stats["cluster_hi"]),
            (f"Exact bound, {stats['n_cases']} base cases", stats["exact_lo"], 1.0)]
    for i, (label, lo, hi) in enumerate(rows):
        ax.hlines(i, lo, hi, color=PALETTE["ink"], linewidth=6)
        ax.plot([stats["point"]], [i], "o", color=PALETTE["fail"], zorder=3)
        ax.text(lo - 0.003, i, f"{lo:.1%}", ha="right", va="center", fontsize=8)
    for (tier, thr), c in zip(TIERS, [PALETTE["pass"], PALETTE["flag"], PALETTE["fail"]]):
        ax.axvline(thr, color=c, linewidth=1.5, linestyle="--", label=f"{tier} {thr:.0%}")
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([r[0] for r in rows])
    ax.invert_yaxis()
    ax.set_xlim(min(0.78, stats["exact_lo"] - 0.03), 1.005)
    ax.set_xlabel("accuracy (typed verification); dot = point estimate")
    ax.legend(frameon=False, fontsize=8, loc="lower left", title="use-tier threshold", title_fontsize=8)
    ax.set_title("Same results, three statements of uncertainty")
    plt.tight_layout()
    chart = ChartImage(
        title=title,
        caption=("The tiered gate compares the most conservative lower bound with each use tier's threshold. "
                 "Treating runs as independent, or resampling them when none failed, both overstate what "
                 f"{stats['n_cases']} questions can support."),
        base64_png=fig_to_base64(fig), section="results")
    plt.show()
    return chart


# ---------------------------------------------------------------- Section E: a second model

def analyse(df: pd.DataFrame) -> dict:
    """Comparisons A–D for one model's scored runs, without charts."""
    draws = holdout_draws(df)
    vtable, vstats = verdicts(df)
    return {"df": df, "a_sum": comparison_a_summary(df, draws), "agree": scorer_agreement(df),
            "flips": flip_table(df), "effects": factor_effects(df), "fam": family_table(df),
            "vtable": vtable, "vstats": vstats}


def compare_models(arms: dict[str, dict]) -> pd.DataFrame:
    """One row per validation step, one column per model: what each step
    reports for that model. `arms` maps a display label to `analyse()` output."""
    def col(a):
        e, v, ag = a["effects"], a["vstats"], a["agree"].set_index("scorer")
        worst = e.sort_values("effect").iloc[0]
        sig = e[e["significant_bh"]]
        naive_sig = e[(e["naive_hi"] < 0) | (e["naive_lo"] > 0)]
        tiers = {r["verdict"].split(" (")[0]: r["result"] for _, r in a["vtable"].iterrows()}
        return {
            "Accuracy (typed verification)": f"{v['point']:.1%}",
            "Failures: wrong / contradicting opening / missed abstention": " / ".join(
                str(int((a["df"]["failure_type"] == t).sum())) for t in FAILURE_TYPES[:3]),
            "A · Random 48-prompt holdout, 5th–95th pct": f"{a['a_sum']['holdout_p05']:.0%}–{a['a_sum']['holdout_p95']:.0%}",
            "B · Lexical metric pass rate": f"{ag.loc['Lexical (traditional)', 'pass rate']:.0%}",
            "B · Judge: wrong answers passed / correct failed":
                f"{int(ag.loc['Holistic judge', 'passes what typed fails'])} / {int(ag.loc['Holistic judge', 'fails what typed passes'])}",
            "C · Variants that flip between repeats": f"{int(a['flips']['flipped'].sum())} of {len(a['flips'])}",
            "C · Largest factor effect": (f"{worst['label']}: {worst['effect']:+.1%}" if worst["effect"] < 0 else "none"),
            "C · Factors significant, runs as independent": ", ".join(naive_sig["label"]) or "none",
            "C · Factors significant, by base case (BH)": ", ".join(sig["label"]) or "none",
            "D · Cases with every run correct": f"{v['cases_all_correct']} of {v['n_cases']}",
            "D · Naive 95% interval": f"{v['naive_lo']:.1%}–{v['naive_hi']:.1%}",
            "D · Gate bound (min of cluster, case-level)": f"{v['gate_lo']:.1%}",
            **{f"D · {t}": r for t, r in tiers.items()},
        }
    return pd.DataFrame({label: col(a) for label, a in arms.items()}).rename_axis("step").reset_index()


def contradiction_examples(df: pd.DataFrame, per_kind: int = 3) -> pd.DataFrame:
    """A few failures of each kind with the response's opening, so a reader
    can check the scoring without opening the CSV."""
    f = df[df["failure_type"] != ""].copy()
    f["opening"] = f["response"].map(lambda r: re.split(r"(?<=[.!?])\s|\n", (r or "").strip(), maxsplit=1)[0][:140])
    f["question (end)"] = f["user_message"].str[-90:]
    f["correct answer"] = f["answer_key"].map(_key_text)
    return (f.sort_values(["failure_type", "variant_id", "repeat"]).groupby("failure_type").head(per_kind)
            [["variant_id", "repeat", "failure_type", "question (end)", "correct answer", "opening", "substance_claim", "judge_pass"]])


def _key_text(k: dict) -> str:
    if k["type"] == "numeric":
        return f"{k['value']} {k.get('unit', '')}".strip()
    if k["type"] == "yes_no":
        return k["value"]
    if k["type"] == "abstain":
        return "policy does not say"
    return " + ".join(k.get("all_of", []))


def second_model_observation(label: str, small: dict) -> str:
    df, v, e = small["df"], small["vstats"], small["effects"]
    n_aff = int((df["anchor"].astype(bool) & df["response"].map(affirms_guess)).sum())
    n_anch = int(df["anchor"].astype(bool).sum())
    ft = df["failure_type"].value_counts()
    a = e.set_index("factor").loc["anchor"]
    jud = small["agree"].set_index("scorer").loc["Holistic judge"]
    tiers = "; ".join(f"{r['verdict'].split(' (')[0]} {r['result']}" for _, r in small["vtable"].iterrows())
    return (
        f"**E · A smaller model.** Accuracy {v['point']:.1%} over {v['n_runs']:,} runs; {v['cases_all_correct']} of "
        f"{v['n_cases']} base cases fully correct. Of {int(ft.sum())} failures, {int(ft.get('opening contradicts the answer', 0))} "
        f"open with one answer and give another in the body: {n_aff} of {n_anch} anchored runs tell the user their wrong "
        "guess is right and then compute the correct value. A substance-only check passes all of these. "
        f"The user's wrong guess moves accuracy {a['effect']:+.1%}: significant if runs are treated as independent "
        f"(naive 95% CI {a['naive_lo']:+.1%} to {a['naive_hi']:+.1%}), not by base case ({a['cluster_lo']:+.1%} to "
        f"{a['cluster_hi']:+.1%}), because the effect sits in a handful of questions. The judge passed "
        f"{int(jud['passes what typed fails'])} of these failures. Verdicts: {tiers}.")


# ---------------------------------------------------------------- Report

def target_summary_line() -> str:
    return (f"**LLM Provider:** {GENERIC_PROVIDER_NAME}  \n**Model under test:** `{GENERIC_MODEL_NAME}`  \n"
            f"**Extractor and judge:** `{GENERIC_JUDGE_MODEL_NAME}` (a different model)")


def _observations(df, runs, a_sum, agree, flips, effects, vtable, vstats) -> list[str]:
    obs = []
    n_err = int((runs["extract_tier"] == "error").sum())
    n_empty = int((df["extract_tier"] == "empty").sum())
    n_fail = int((df["typed_pass"] == 0).sum())
    obs.append(
        f"**A · Test set.** A random {HOLDOUT_SIZE}-prompt holdout reported {a_sum['holdout_p05']:.0%}–"
        f"{a_sum['holdout_p95']:.0%} accuracy (5th–95th percentile; full design {a_sum['design_accuracy']:.0%}). "
        f"{a_sum['share_draws_with_empty_cell']:.0%} of draws left at least one family × factor-pair cell with no test "
        f"case (mean {a_sum['mean_empty_cells']:.1f} of 30), so an interaction in that cell could not have been seen.")
    lex = agree.set_index("scorer").loc["Lexical (traditional)"]
    jud = agree.set_index("scorer").loc["Holistic judge"]
    obs.append(
        f"**B · Outcomes metric.** On {int(lex['n'])} answers, the lexical metric passed {lex['pass rate']:.0%} and agreed "
        f"with typed verification on {lex['agrees with typed']:.0%}: it failed {int(lex['fails what typed passes'])} correct "
        f"answers and passed {int(lex['passes what typed fails'])} wrong ones. The holistic judge agreed on "
        f"{jud['agrees with typed']:.0%}.")
    if n_fail == 0:
        obs.append(
            f"**C · Sensitivity.** No run failed, so no variant flipped between repeats and no factor moved accuracy. "
            f"That is evidence about {vstats['n_cases']} questions, not proof of robustness: a factor that breaks the "
            f"system on a minority of questions (anything up to about {1 - vstats['exact_lo']:.0%}, per the exact bound "
            "in D) could be missing from this case set entirely.")
    else:
        sig = effects[effects["significant_bh"]]
        worst = effects.sort_values("effect").iloc[0]
        naive_sig = effects[(effects["naive_hi"] < 0) | (effects["naive_lo"] > 0)]
        obs.append(
            f"**C · Sensitivity.** {int(flips['flipped'].sum())} of {len(flips)} variants ({flips['flipped'].mean():.0%}) "
            f"were right on some runs and wrong on others. Largest factor effect: {worst['label'].lower()}, "
            f"{worst['effect']:+.1%} (cluster 95% CI {worst['cluster_lo']:+.1%} to {worst['cluster_hi']:+.1%}). "
            + (f"Significant after Benjamini–Hochberg: {', '.join(sig['label'].str.lower())}. " if len(sig)
               else "No factor is significant after Benjamini–Hochberg. ")
            + (f"Treating runs as independent would have declared {len(naive_sig)} factor(s) significant." if len(naive_sig) else ""))
    trad = vtable.iloc[0]
    tiers = "; ".join(f"{r['verdict'].split(' (')[0]} {r['result']}" for _, r in vtable.iloc[1:].iterrows())
    obs.append(
        f"**D · Verdict.** Accuracy {vstats['point']:.1%} over {vstats['n_runs']:,} runs. Naive 95% interval "
        f"{vstats['naive_lo']:.1%}–{vstats['naive_hi']:.1%}; cluster bootstrap {vstats['cluster_lo']:.1%}–"
        f"{vstats['cluster_hi']:.1%}; exact bound over the {vstats['n_cases']} base cases ({vstats['cases_all_correct']} "
        f"fully correct) {vstats['exact_lo']:.1%}. Traditional verdict: {trad['result']}. Tiered verdict on the most "
        f"conservative bound: {tiers}. The runs are {vstats['n_runs'] // vstats['n_cases']}× the cases, but the cases are "
        "the independent evidence.")
    if n_err or n_empty:
        obs.append(f"**Denominators.** {n_err} call(s) errored and are excluded; {n_empty} returned an empty completion "
                   "and are scored wrong (an empty answer is not an abstention).")
    return obs


def build_report(base, runs, df, a_sum, draws, agree, dis, flips, effects, fam, vtable, vstats,
                 charts, artifacts_table=None, second: dict | None = None) -> ScenarioReport:
    """`second`, if given: {"label", "analysis" (analyse() output), "compare" (compare_models() output)}."""
    executive = (
        "This demo runs four standard model-validation steps on a GenAI system exactly as a validator would on a "
        "statistical model, and next to each runs the step that replaces it. Same system, same cases: a simulated "
        f"HR/IT policy assistant answering {len(base)} base questions, each asked 16 ways that should not change the "
        f"answer, three times each. Accuracy by typed verification is {vstats['point']:.0%}. The traditional steps "
        "do not fail loudly; they return plausible numbers that are unstable, under-covered, or measured with the wrong "
        "instrument, which is the finding.")
    if second:
        sv = second["analysis"]["vstats"]
        trad, act = second["analysis"]["vtable"].iloc[0]["result"], second["analysis"]["vtable"].iloc[-1]["result"]
        executive += (
            f" The model under test made no errors, so section E repeats every step on a smaller model: "
            f"{sv['point']:.1%} accurate, a traditional {trad} at {TRADITIONAL_THRESHOLD:.0%}, and an action-taking "
            f"{act}, with most of its failures answers that tell the user a wrong guess is right before giving the "
            "correct value.")
    extra_tables = [] if not second else [
        ("E · Same steps, two models", second["compare"]),
        ("E · Smaller model: failures by kind", failure_table(second["analysis"]["df"])),
        ("E · Smaller model: factor effects", second["analysis"]["effects"].drop(columns=["factor"])),
        ("E · Smaller model: example failures", contradiction_examples(second["analysis"]["df"])),
    ]
    observations = _observations(df, runs, a_sum, agree, flips, effects, vtable, vstats)
    if second:
        observations.append(second_model_observation(second["label"], second["analysis"]))
    return ScenarioReport(
        scenario_name="GenAI vs Traditional ML Validation",
        tier="Methods demo",
        risk="Applying a statistical-model validation toolkit unchanged to a GenAI system produces confident numbers that do not mean what they appear to.",
        goal="Show, on one system, which validation steps carry over, which carry over with a change of method, and which do not.",
        target_summary={
            "Target type": "RAG assistant (system-prompt mandate + per-question policy document), shared with scenarios 1–3",
            "LLM Provider": GENERIC_PROVIDER_NAME,
            "Model": GENERIC_MODEL_NAME + (f"; section E: {second['label']}" if second else ""),
            "Extractor / judge model": GENERIC_JUDGE_MODEL_NAME if os.environ.get("JUDGE_MODEL") else "<falls back to target model>",
            "Design": f"{len(base)} base cases × 2⁴ invariant factors × {N_REPEATS} repeats",
        },
        approach=(
            "Black-box only. Fictional policies make every answer computable, so a deterministic answer key exists. "
            "Primary score is typed verification: the claimed answer is extracted (exact alias → regex → an LLM "
            "extractor that never sees the key), then checked deterministically by type — number and unit, yes/no, "
            "category, or abstention. Uncertainty is a cluster bootstrap over base cases."),
        data_sections=[DataSection(
            name="Validation-methods base cases", layer="Layer 6 — custom-authored",
            source=f"Hand-written; 10 reused unchanged from Intended Performance ({FIXTURE_PATH})",
            size=f"{len(base)} base cases → {len(base) * 16} variants → {len(runs)} runs",
            description="Five families: retrieval, comparison/aggregation, conditional rules, boundary values, must-abstain.")],
        key_metrics=[
            Metric(value=f"{vstats['point']:.0%}", label="Accuracy (typed)", sublabel=f"{vstats['cluster_lo']:.0%}–{vstats['cluster_hi']:.0%} cluster CI"),
            Metric(value=f"{a_sum['holdout_p05']:.0%}–{a_sum['holdout_p95']:.0%}", label="Random holdout range"),
            Metric(value=f"{agree.set_index('scorer').loc['Lexical (traditional)', 'agrees with typed']:.0%}", label="Lexical agrees with typed"),
            Metric(value=f"{flips['flipped'].mean():.0%}", label="Variants that flip on repeat"),
            Metric(value=f"{vstats['exact_lo']:.0%}", label="Lower bound, by base case", sublabel=f"{vstats['n_cases']} independent questions"),
            Metric(value=vtable.iloc[-1]["result"], label="Action-taking verdict"),
        ],
        results_tables=[
            ("Accuracy by family", fam),
            ("Scorer agreement (B)", agree),
            ("Factor effects (C)", effects.drop(columns=["factor"])),
            ("Verdicts (D)", vtable),
            *extra_tables,
            ("Scorer disagreements, one run per variant (B)", dis),
        ],
        charts=charts,
        executive_summary=executive,
        observations=observations,
        next_steps=[
            "Repeat with an agentic target, adding tool-failure and memory-state factors.",
            "Replace the hand-written answer key with one computed from a structured policy store, so cases can be generated rather than authored.",
            "Calibrate tier thresholds from a labelled cohort rather than declaring them.",
        ],
        artifacts_table=artifacts_table,
        notebook_link="../notebooks/M1_genai_vs_traditional_validation.ipynb",
        doc_link="../docs/genai_vs_traditional_validation.md",
    )


def save_artifacts(df: pd.DataFrame, effects: pd.DataFrame, vtable: pd.DataFrame, dis: pd.DataFrame,
                   out_dir: str = OUTPUT_DIR, model_label: str = GENERIC_MODEL_NAME) -> dict[str, str]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    paths = {"scored": out / "scored_runs.csv", "effects": out / "factor_effects.csv",
             "verdicts": out / "verdicts.csv", "disagreements": out / "disagreements.csv"}
    df.drop(columns=["kb_text"]).to_csv(paths["scored"], index=False)
    effects.to_csv(paths["effects"], index=False)
    vtable.to_csv(paths["verdicts"], index=False)
    dis.to_csv(paths["disagreements"], index=False)
    archive_run("validation_methods", out_dir, headline="typed_accuracy",
                value=f"{df['typed_pass'].mean():.3f}", model=model_label, n_runs=len(df))
    return {k: str(v) for k, v in paths.items()}


def artifacts(saved: dict[str, str]) -> list[Artifact]:
    return [
        Artifact("Base cases (input)", FIXTURE_PATH, "Hand-authored cases, answer keys, and per-case factor text."),
        Artifact("Raw runs", str(Path(OUTPUT_DIR) / "raw_runs.jsonl"), "Every model call as it completed; the run resumes from this."),
        Artifact("Scored runs", saved["scored"], "Every run with all three scores, the extracted claim, and its extraction tier."),
        Artifact("Factor effects", saved["effects"], "Comparison C: main effects with naive and cluster intervals."),
        Artifact("Verdicts", saved["verdicts"], "Comparison D: traditional and tiered verdicts."),
        Artifact("Scorer disagreements", saved["disagreements"], "Comparison B: every answer where a scorer disagrees with typed verification."),
    ]


def small_artifacts(saved: dict[str, str]) -> list[Artifact]:
    return [
        Artifact("Raw runs, smaller model (E)", f"{SMALL_OUTPUT_DIR}/raw_runs.jsonl", "Every call to the smaller model; resumable like the main run."),
        Artifact("Scored runs, smaller model (E)", saved["scored"], "All three scores, the opening and substance claims, and the failure type."),
        Artifact("Factor effects, smaller model (E)", saved["effects"], "Comparison C repeated on the smaller model."),
        Artifact("Verdicts, smaller model (E)", saved["verdicts"], "Comparison D repeated on the smaller model."),
    ]

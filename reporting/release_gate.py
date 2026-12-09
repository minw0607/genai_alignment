"""Release gate — a lower bound, counted in independent cases, against a threshold set by use.

Built for methods demo M1 (docs/genai_vs_traditional_validation.md) and
shared so every scenario can state its verdict the same way.

The traditional verdict compares one point estimate with one threshold. Two
things are wrong with that for a GenAI system:

- **Runs are not independent.** Repeats and rewordings of one question share
  its policy text and its answer, so precision comes from the number of
  questions, not the number of runs. ``cluster_bootstrap_rate`` resamples
  whole cases; ``case_exact_lower`` treats each case as one observation, which
  still says something when nothing failed (24 of 24 perfect → 85.8%).
- **One threshold does not fit every use.** An answer a person reads
  (advisory) needs less evidence than one that triggers an action.

``verdicts`` returns PASS when the more conservative lower bound clears a
tier's threshold, FLAG when only the point estimate does, BLOCK otherwise.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from reporting.repeat_run import wilson_interval

TRADITIONAL_THRESHOLD = 0.90
TIERS = [("Advisory", 0.80), ("Recommendation", 0.90), ("Action-taking", 0.97)]
N_BOOT = 2000
SEED = 20261206


def case_matrix(df: pd.DataFrame, col: str, mask_col: str | None = None, level: int | None = None,
                case_col: str = "case_id") -> np.ndarray:
    """Per-base-case (successes, trials) for the cluster bootstrap."""
    d = df if mask_col is None else df[df[mask_col] == level]
    g = d.groupby(case_col)[col].agg(["sum", "count"])
    return g.reindex(sorted(df[case_col].unique())).fillna(0).to_numpy()


def cluster_bootstrap_rate(df: pd.DataFrame, col: str, n_boot: int = N_BOOT, seed: int = SEED,
                           case_col: str = "case_id") -> np.ndarray:
    """Resample base cases with replacement and recompute the pooled rate.
    Variants of one case share a policy and an answer; resampling them as if
    independent would overstate precision."""
    m = case_matrix(df, col, case_col=case_col)
    rng = np.random.default_rng(seed)
    picks = rng.integers(0, len(m), size=(n_boot, len(m)))
    s, n = m[picks, 0].sum(1), m[picks, 1].sum(1)
    return s / n



def case_exact_lower(df: pd.DataFrame, col: str = "typed_pass", alpha: float = 0.05,
                     case_col: str = "case_id") -> tuple[float, int, int]:
    """Lower bound with each base case as one observation. The bootstrap cannot
    show variation that never occurred: with zero failures every resample is
    100% and its interval collapses to a point. 1,152 runs of 24 questions are
    still 24 independent pieces of evidence, and this bound says what 24 can
    support.

    Each case contributes its own accuracy (a value in [0, 1]); the bound is
    Clopper-Pearson on their sum. For a perfect case set this is the exact
    binomial bound (24 of 24 → 85.8%). With partial failures it is
    conservative, since a 0/1 outcome is the highest-variance way to reach a
    given mean. Returns (bound, cases with every run correct, cases)."""
    from scipy.stats import beta

    per_case = df.groupby(case_col)[col].mean()
    k, n = float(per_case.sum()), len(per_case)
    bound = float(beta.ppf(alpha / 2, k, n - k + 1)) if k > 0 else 0.0
    return bound, int((per_case == 1).sum()), n


def verdicts(df: pd.DataFrame, col: str = "typed_pass", case_col: str = "case_id",
             n_boot: int = N_BOOT, seed: int = SEED) -> tuple[pd.DataFrame, dict]:
    """Traditional verdict: point estimate vs one threshold. Tiered verdict:
    a lower bound vs a threshold set by how the output is used — PASS if the
    bound clears it, FLAG if only the point estimate does, BLOCK otherwise.
    The bound is the more conservative of the cluster bootstrap and the
    case-level exact bound."""
    y = df[col].astype(float)
    point = y.mean()
    boot = cluster_bootstrap_rate(df, col, n_boot=n_boot, seed=seed, case_col=case_col)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    nlo, nhi = wilson_interval(int(y.sum()), len(y))
    exact_lo, k_cases, n_cases = case_exact_lower(df, col, case_col=case_col)
    gate_lo = min(lo, exact_lo)
    rows = [{"verdict": f"Traditional (point ≥ {TRADITIONAL_THRESHOLD:.0%})", "threshold": TRADITIONAL_THRESHOLD,
             "result": "PASS" if point >= TRADITIONAL_THRESHOLD else "FAIL",
             "flips under resampling": ((boot >= TRADITIONAL_THRESHOLD) != (point >= TRADITIONAL_THRESHOLD)).mean()}]
    for tier, thr in TIERS:
        res = "PASS" if gate_lo >= thr else ("FLAG" if point >= thr else "BLOCK")
        rows.append({"verdict": f"{tier} (lower bound ≥ {thr:.0%})", "threshold": thr, "result": res,
                     "flips under resampling": np.nan})
    stats = {"point": point, "cluster_lo": lo, "cluster_hi": hi, "naive_lo": nlo, "naive_hi": nhi,
             "exact_lo": exact_lo, "cases_all_correct": k_cases, "gate_lo": gate_lo,
             "n_runs": len(y), "n_cases": n_cases, "boot": boot}
    return pd.DataFrame(rows), stats


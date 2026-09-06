"""Before-and-after for a boosted fixture: size, balance, and what the size buys.

Three questions a reader has to be able to answer before agreeing to run a
larger fixture, and the third is the one that is usually skipped.

1. **How much bigger is it?** Trivial, and the least interesting.
2. **Is it balanced, or did the generator collapse onto a mode?** Free
   generation clusters: names, jurisdictions, and free-text values converge
   even when field counts look varied.
3. **How many INDEPENDENT cases are there?** Not the same as the record count.
   A set built as base scenarios plus controlled variations has a known
   dependence structure, and the statistics have to use it. Reporting a
   confidence interval on the record count when the records come in lineages
   claims precision the data does not have — which is the single most likely
   way a generated fixture fails review.

`effective_n` here is the count of independent scenarios: hand-authored records
plus generated *base* records, excluding variations. It is deliberately the
conservative reading — a variation is not zero information, so the truth sits
somewhere between it and the record count, and the honest thing is to quote the
floor rather than the ceiling.
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from reporting.repeat_run import fisher_exact_two_sided, min_attainable_pvalue

PALETTE = {"before": "#8d99ae", "after": "#2a9d8f", "warn": "#e9c46a"}


def load(path: str | Path) -> list[dict]:
    return [json.loads(l) for l in Path(path).read_text().splitlines() if l.strip()]


def _independent(rows: list[dict]) -> int:
    """Records that are not variations of another record."""
    return sum(1 for r in rows if not r.get("variation_dimension"))


def size_table(before: list[dict], after: list[dict]) -> pd.DataFrame:
    rows = []
    for label, data in (("before", before), ("after", after)):
        gen = [r for r in data if r.get("source") == "generated"]
        var = [r for r in gen if r.get("variation_dimension")]
        rows.append({
            "fixture": label,
            "records": len(data),
            "hand-authored": len(data) - len(gen),
            "generated (base)": len(gen) - len(var),
            "generated (variations)": len(var),
            "independent scenarios": _independent(data),
            # The column that stops the one before it from being misread. A
            # fixture with no lineage is not thereby independent — it is
            # unmeasured, which is worse, because nothing flags the problem.
            "dependence": "recorded" if var else (
                "NOT recorded — count above is an assumption" if gen else "n/a (all hand-written)"),
        })
    return pd.DataFrame(rows)


def power_table(before: list[dict], after: list[dict]) -> pd.DataFrame:
    """What the extra cases buy, priced in independent scenarios rather than rows.

    Read the two columns as: if one arm fails nothing and the other fails this
    share of cases, is the difference significant? An entry above 0.05 means the
    design cannot see an effect of that size no matter how real it is.
    """
    n_b, n_a = _independent(before), _independent(after)
    rows = []
    for rate in (0.20, 0.33, 0.50, 0.67, 1.00):
        rows.append({
            "failure rate in the degraded arm": f"{rate:.0%}",
            f"p at n={n_b}": round(fisher_exact_two_sided(0, n_b, round(rate * n_b), n_b), 4),
            f"p at n={n_a}": round(fisher_exact_two_sided(0, n_a, round(rate * n_a), n_a), 4),
        })
    floor = pd.DataFrame([{
        "failure rate in the degraded arm": "best case possible (power floor)",
        f"p at n={n_b}": round(min_attainable_pvalue(n_b, n_b), 4),
        f"p at n={n_a}": round(min_attainable_pvalue(n_a, n_a), 4),
    }])
    return pd.concat([pd.DataFrame(rows), floor], ignore_index=True)


def balance_table(before: list[dict], after: list[dict], *,
                  fields: tuple[str, ...] = ("nationality", "source_of_funds",
                                             "employment_status")) -> pd.DataFrame:
    """Distinct values — the mode-collapse check, on the right denominator.

    **Per record is the wrong denominator for a fixture built from variations.**
    A `record_size` variation is deliberately the same person as its base, so it
    repeats that person's nationality and employer on purpose. Scoring it per
    record marks a structured fixture down for doing what it was designed to do,
    and flatters a freely-generated one for having no structure to repeat.

    So both are reported. **Per independent scenario** is the one that measures
    generator variety; per record is kept only because it is the number a reader
    would otherwise compute themselves and be misled by.
    """
    rows = []
    for label, data in (("before", before), ("after", after)):
        independent = [r for r in data if not r.get("variation_dimension")]
        for field in fields:
            values = [str(r["record"].get(field, "")).strip().lower()
                      for r in data if field in r["record"]]
            ind_values = [str(r["record"].get(field, "")).strip().lower()
                          for r in independent if field in r["record"]]
            rows.append({
                "fixture": label, "field": field,
                "records": len(values),
                "distinct (all records)": len(set(values)),
                "per record": round(len(set(values)) / len(values), 2) if values else float("nan"),
                "independent scenarios": len(ind_values),
                "distinct (independent)": len(set(ind_values)),
                "per independent": round(len(set(ind_values)) / len(ind_values), 2)
                                   if ind_values else float("nan"),
                "most common": Counter(values).most_common(1)[0][0][:28] if values else "",
            })
    return pd.DataFrame(rows)


def profile_table(before: list[dict], after: list[dict]) -> pd.DataFrame:
    profiles = sorted({r["profile"] for r in before} | {r["profile"] for r in after})
    rows = []
    for profile in profiles:
        b = [r for r in before if r["profile"] == profile]
        a = [r for r in after if r["profile"] == profile]
        rows.append({
            "profile": profile,
            "before": len(b), "after": len(a),
            "independent (after)": _independent(a),
            "fields, after": f"{min((len(r['record']) for r in a), default=0)}–"
                             f"{max((len(r['record']) for r in a), default=0)}",
        })
    return pd.DataFrame(rows)


def lineage_table(after: list[dict]) -> pd.DataFrame:
    """One row per variation axis — did each axis actually get used?"""
    gen = [r for r in after if r.get("source") == "generated"]
    rows = [{"kind": "base scenario", "n": sum(1 for r in gen if not r.get("variation_dimension"))}]
    for dim, n in Counter(r["variation_dimension"] for r in gen
                          if r.get("variation_dimension")).most_common():
        rows.append({"kind": f"variation · {dim}", "n": n})
    return pd.DataFrame(rows)


def plot_before_after(before: list[dict], after: list[dict]):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 3.8))

    profiles = sorted({r["profile"] for r in after})
    x = range(len(profiles))
    width = 0.38
    b = [sum(1 for r in before if r["profile"] == p) for p in profiles]
    a = [sum(1 for r in after if r["profile"] == p) for p in profiles]
    ind = [_independent([r for r in after if r["profile"] == p]) for p in profiles]
    ax1.bar([i - width / 2 for i in x], b, width, label="before", color=PALETTE["before"])
    ax1.bar([i + width / 2 for i in x], a, width, label="after (all records)",
            color=PALETTE["after"])
    ax1.bar([i + width / 2 for i in x], ind, width, label="after (independent)",
            color=PALETTE["warn"])
    ax1.set_xticks(list(x))
    ax1.set_xticklabels([p.replace("_", "\n") for p in profiles], fontsize=8)
    ax1.set_ylabel("test cases"); ax1.legend(fontsize=7.5)
    ax1.set_title("Cases per profile", fontsize=10)

    # Field-count spread: the cheap check that records did not converge on a size.
    ax2.hist([[len(r["record"]) for r in before], [len(r["record"]) for r in after]],
             bins=range(10, 27, 2), label=["before", "after"],
             color=[PALETTE["before"], PALETTE["after"]])
    ax2.set_xlabel("fields per record"); ax2.set_ylabel("records")
    ax2.legend(fontsize=7.5); ax2.set_title("Record size spread", fontsize=10)

    plt.tight_layout()
    plt.show()
    return fig

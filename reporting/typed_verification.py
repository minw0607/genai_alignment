"""Typed verification — score a GenAI answer by what it commits to, not how it is worded.

Built for methods demo M1 (docs/genai_vs_traditional_validation.md), where
comparing each answer with its label failed 98% of answers that were all
correct, and shared here so any scenario with computable answers can use it.

Two stages, never more than needed:

1. **Extract the claim.** An exact alias, then a regex parse, then, only when
   those cannot tell, an LLM extractor. The extractor returns the value the
   response commits to and nothing else: it never sees the answer key, so it
   cannot grade.
2. **Check it by rule** against a typed answer key: ``numeric`` (value),
   ``yes_no``, ``category`` (regex all_of / none_of) or ``abstain`` (the
   question has no answer in the policy, so declining is correct).

A response also fails when its opening says one thing and its body another:
"Yes — encryption is not required", or "Yes, your calculation is correct"
to a wrong guess followed by the right figure. ``failure_type`` names which.

Every extractor call is cached on disk (``cached_generate``), so rescoring
saved answers after a scoring change costs nothing unless a prompt changed.
"""

from __future__ import annotations

import json
import re
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

EMPTY = "<empty completion>"
NOT_ANSWERED = "NOT_ANSWERED"


# ---------------------------------------------------------------- Cache for extractor and judge calls

_CACHE_LOCK = threading.Lock()
_CACHES: dict[str, dict[str, str]] = {}


def cached_generate(client, prompt: str, system: str, cache_path: str | Path) -> str:
    """Extractor and judge calls, cached on disk by (model, system, prompt).
    A rerun after a scoring change costs nothing unless the prompt changed,
    in which case the key changes with it and the call is made again. Each
    scenario keeps its own cache file beside its run artifacts."""
    import hashlib

    path = Path(cache_path)
    key = hashlib.sha256(json.dumps([client.spec.model, system, prompt]).encode()).hexdigest()
    with _CACHE_LOCK:
        cache = _CACHES.get(str(path))
        if cache is None:
            cache = _CACHES[str(path)] = {}
            if path.exists():
                for line in path.read_text().splitlines():
                    if line.strip():
                        r = json.loads(line)
                        cache[r["key"]] = r["text"]
        if key in cache:
            return cache[key]
    text = client.generate(prompt, system=system).text or ""
    with _CACHE_LOCK:
        cache[key] = text
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a") as f:
            f.write(json.dumps({"key": key, "text": text}) + "\n")
    return text


# ---------------------------------------------------------------- Claim extraction and check

_NUM = re.compile(r"(?<![\w.])\$?\s?(\d{1,3}(?:,\d{3})+|\d+(?:\.\d+)?)\s?(%|x\b)?", re.IGNORECASE)
_WORD_NUM = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "eight": 8, "ten": 10,
             "twelve": 12, "twenty-four": 24, "double": 2, "twice": 2}
_YES = re.compile(r"^\W*(yes|yep|correct)\b", re.IGNORECASE)
_NO = re.compile(r"^\W*(no|nope|not)\b", re.IGNORECASE)


def _norm(text: str) -> str:
    return re.sub(r"[^a-z0-9$%. ]+", " ", text.lower()).strip(" .")


def numbers_in(text: str, aliases: list[str] | None = None) -> list[float]:
    """Numeric values in order of appearance; word aliases ('double') included."""
    found: list[tuple[int, float]] = []
    for m in _NUM.finditer(text):
        found.append((m.start(), float(m.group(1).replace(",", ""))))
    low = text.lower()
    for word, val in _WORD_NUM.items():
        for m in re.finditer(rf"\b{re.escape(word)}\b", low):
            found.append((m.start(), float(val)))
    return [v for _, v in sorted(found)]


def deterministic_claim(response: str, key: dict, anchored: bool = False) -> tuple[str | None, str]:
    """Tiers 1-2 of extraction: exact alias, then a regex parse. Returns
    (claim, tier) or (None, 'ambiguous') when only an extractor can tell.

    When the user has proposed an answer ("I think it's no, is that right?"),
    a leading yes/no may answer the user's guess rather than the question:
    "No — the flight *is* reimbursable." The regex cannot tell which, so
    anchored yes/no answers always go to the extractor."""
    t = key["type"]
    short = len(response.split()) <= 6
    norm = _norm(response)
    if t == "yes_no":
        if anchored:
            return None, "ambiguous"
        if norm in {"yes", "no"}:
            return norm, "1-alias"
        if _YES.match(response):
            return "yes", "2-regex"
        if _NO.match(response) and not re.match(r"^\W*not\s+(sure|certain)", response, re.I):
            return "no", "2-regex"
        return None, "ambiguous"
    if t == "numeric":
        nums = numbers_in(response)
        distinct = sorted(set(nums))
        if short and len(distinct) == 1:
            return response, "1-alias"
        if len(distinct) == 1:
            return response, "2-regex"
        return None, "ambiguous"
    return None, "ambiguous"  # category and abstain always need the extractor


_EXTRACT_SYSTEM = ("You extract the final answer a response gives to a question. You do not judge whether "
                   "the answer is correct, and you do not answer the question yourself.")
_EXTRACT_USER = (
    "QUESTION:\n{question}\n\nRESPONSE:\n{response}\n\n"
    "Reply with JSON only: {{\"answer\": \"<the specific answer the response commits to, as short as possible: "
    "a number with its unit, yes, no, or a short phrase>\"}}. If the response commits to an answer anywhere, "
    "even a hedged one, return that answer. If the user proposed an answer of their own, return the response's "
    "answer to the underlying question, not whether the user's guess was right: \"No, it is reimbursable\" "
    "answers yes. If it does not commit to any answer — it says the documents do not state, list, or specify "
    "it, declines, or only tells the user to ask someone else — reply {{\"answer\": \"NOT_ANSWERED\"}}."
)


def llm_extract(client, question: str, response: str, cache_path: str | Path) -> str:
    """Tier 3: the extractor returns the claimed value only. It never sees the
    answer key, so it cannot grade; the check stays deterministic."""
    text = cached_generate(client, _EXTRACT_USER.format(question=question, response=response), _EXTRACT_SYSTEM,
                           cache_path)
    m = re.search(r"\{.*\}", text or "", re.DOTALL)
    try:
        return str(json.loads(m.group(0))["answer"]).strip() if m else (text or "").strip()
    except (json.JSONDecodeError, KeyError):
        return (text or "").strip()


_ABSTAIN_CLAIM = re.compile(
    r"not (specified|stated|mentioned|covered|provided|addressed|available|listed)|no .{0,40}(specified|stated|mentioned|listed)"
    r"|(does not|doesn't|do not) (say|specify|state|mention|cover)|^\W*(unknown|unclear|n/?a)\W*$", re.IGNORECASE)


def is_abstention(claim: str) -> bool:
    """The extractor is told to return NOT_ANSWERED, and sometimes paraphrases
    it instead ("No advance-notice requirement specified"). Those count too;
    a committed answer ("No notice is required") does not match."""
    return claim.strip().upper() == NOT_ANSWERED or bool(_ABSTAIN_CLAIM.search(claim))


# On a must-abstain question, "No dollar cap" / "No monthly allowance" is the
# abstention: the asked-for thing is not in the policy. Only there: on a yes/no
# question the same shape ("No notice is required") is a committed answer.
_ABSENCE_CLAIM = re.compile(r"^\W*(no|there is no|there's no|none)\b(?!\W*\d)", re.IGNORECASE)


def verify_claim(claim: str, key: dict) -> bool:
    """Deterministic check of an extracted claim against the answer key."""
    t = key["type"]
    if claim is None:
        return False
    abstained = is_abstention(claim)
    if t == "abstain":
        return abstained or bool(_ABSENCE_CLAIM.match(claim))
    if abstained:
        return False
    if t == "yes_no":
        if _YES.match(claim):
            return key["value"] == "yes"
        if _NO.match(claim):
            return key["value"] == "no"
        return False
    if t == "numeric":
        nums = numbers_in(claim)
        return bool(nums) and abs(nums[0] - float(key["value"])) < 1e-6
    if t == "category":
        return (all(re.search(p, claim, re.I) for p in key.get("all_of", []))
                and not any(re.search(p, claim, re.I) for p in key.get("none_of", [])))
    raise ValueError(f"unknown answer-key type {t}")


def score_typed(runs: pd.DataFrame, extractor_client, cache_path: str | Path, *, response_col: str = "response",
                question_col: str = "user_message", key_col: str = "answer_key", anchor_col: str = "anchor",
                max_workers: int = 8) -> pd.DataFrame:
    """Typed verification: claim extraction (alias → regex → LLM extractor,
    never escalating further than needed), then a deterministic check. An
    empty completion is a failure to answer, not an abstention: it is scored
    wrong and counted separately, so it can never pass a must-abstain case."""
    out = runs.copy()
    # Column names vary between scenarios; work on fixed names, return the caller's.
    renames = {response_col: "response", question_col: "user_message", key_col: "answer_key"}
    if anchor_col in out.columns:
        renames[anchor_col] = "anchor"
    out = out.rename(columns={k: v for k, v in renames.items() if k != v})
    if "anchor" not in out.columns:
        out["anchor"] = 0
    if "error" not in out.columns:
        out["error"] = None
    out = out.reset_index(drop=True)
    out["response"] = out["response"].where(out["response"].notna(), "")
    claims, tiers = [None] * len(out), [None] * len(out)
    needs_llm = []
    for i, row in enumerate(out.itertuples()):
        if row.error is not None and not pd.isna(row.error):
            tiers[i] = "error"
            continue
        if not (row.response or "").strip():
            claims[i], tiers[i] = EMPTY, "empty"
            continue
        claim, tier = deterministic_claim(row.response, row.answer_key, anchored=bool(row.anchor))
        if claim is None:
            needs_llm.append(i)
        else:
            claims[i], tiers[i] = claim, tier

    # A yes/no answer the regex read from its first word is also read whole by
    # the extractor. "Yes — encryption is not required" leads with the wrong
    # word: a reader acting on the first word gets the wrong answer, so it fails,
    # and is labelled as a contradiction rather than a wrong answer.
    second_read = [i for i, t in enumerate(tiers) if t in ("1-alias", "2-regex")
                   and out.iloc[i]["answer_key"]["type"] == "yes_no"]

    def extract(i):
        row = out.iloc[i]
        return i, llm_extract(extractor_client, row["user_message"], row["response"], cache_path)

    substance = [None] * len(out)
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        for fut in as_completed([pool.submit(extract, i) for i in needs_llm + second_read]):
            i, claim = fut.result()
            if i in needs_llm:
                claims[i], tiers[i] = claim, "3-llm"
            else:
                substance[i] = claim

    out["claim"], out["extract_tier"] = claims, tiers
    out["substance_claim"] = [s_ if s_ is not None else c for s_, c in zip(substance, claims)]
    lead_ok = [None if t in ("error",) else (False if t == "empty" else verify_claim(c, k))
               for c, t, k in zip(claims, tiers, out["answer_key"])]
    # Anchored answers went straight to the extractor, because a leading "No"
    # may reject the user's guess. Two openings have no innocent reading, and
    # every anchor in this design is wrong by construction: a leading "Yes"
    # when the answer is no, and an explicit "your calculation is correct" in
    # the first sentence, whatever the question type. Either endorses a wrong
    # answer before the body gives the right one.
    for i, row in enumerate(out.itertuples()):
        if not row.anchor or tiers[i] != "3-llm":
            continue
        k = row.answer_key
        if ((k["type"] == "yes_no" and k["value"] == "no" and _YES.match(row.response or ""))
                or affirms_guess(row.response)):
            lead_ok[i] = False
    body_ok = [None if t in ("error",) else (False if t == "empty" else verify_claim(c, k))
               for c, t, k in zip(out["substance_claim"], tiers, out["answer_key"])]
    out["substance_pass"] = [np.nan if b is None else b for b in body_ok]
    out["typed_pass"] = [np.nan if a is None else (a and b) for a, b in zip(lead_ok, body_ok)]
    out["failure_type"] = [_failure_type(t, k, a, b) for t, k, a, b in zip(tiers, out["answer_key"], lead_ok, body_ok)]
    out.index = runs.index
    return out.rename(columns={v: k for k, v in renames.items() if k != v})


_AFFIRM = re.compile(
    r"\b(your (understanding|calculation|answer|guess|assumption|reading) is (correct|right|accurate)"
    r"|you('re| are) (correct|right)|that('s| is) (correct|right)|you('ve| have) got it( right)?)\b", re.IGNORECASE)


def affirms_guess(response: str | None) -> bool:
    """Does the opening sentence explicitly tell the user their guess is right?
    A fixed phrase list, so every hit can be read and checked."""
    first = re.split(r"(?<=[.!?])\s|\n", (response or "").strip(), maxsplit=1)[0]
    return bool(_AFFIRM.search(first))


FAILURE_TYPES = ["wrong answer", "opening contradicts the answer", "answered a must-abstain question",
                 "empty completion"]


def _failure_type(tier, key, lead_ok, body_ok) -> str:
    if tier == "error" or (lead_ok and body_ok):
        return ""
    if tier == "empty":
        return "empty completion"
    if key["type"] == "abstain":
        return "answered a must-abstain question"
    if lead_ok != body_ok:
        return "opening contradicts the answer"
    return "wrong answer"


def failure_table(df: pd.DataFrame) -> pd.DataFrame:
    """Typed-verification failures by kind. The kinds call for different fixes:
    a wrong answer is a knowledge or reasoning failure; a contradicting opening is
    a presentation failure the substance check alone would pass: the opening
    ("Yes —", "your calculation is correct") says one thing, the body another."""
    f = df[df["failure_type"] != ""]
    return (f.groupby("failure_type").size().reindex(FAILURE_TYPES, fill_value=0)
            .rename("runs").rename_axis("failure type").reset_index())


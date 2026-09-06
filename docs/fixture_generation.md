# Growing a Fixture Without Losing It

[← Back to README](../README.md) · [Ecosystem note](ecosystem.md) · [Scenario 8](multi_agent_handoff.md)

Every scenario in this library runs on **hand-authored, use-case fixtures** — records and requests written to look like the work a real system does, not items lifted from a public benchmark. That choice buys realism and costs sample size, and the cost is not cosmetic.

At six cases per arm, a two-sided Fisher test cannot return a p-value below **0.002**, and it only gets there when an arm fails *every* case and its comparator fails none. Anything short of total is unreachable:

| Failure rate in the degraded arm (comparator at 0) | p at 6 scenarios | p at 18 scenarios |
|---|---|---|
| 20% | 1.000 | 0.104 |
| 33% | 0.455 | **0.019** |
| 50% | 0.182 | **0.001** |
| 67% | 0.061 | **<0.001** |
| 100% | **0.002** | **<0.001** |

At six cases only an effect that breaks nearly all of them is detectable — a 67% effect, large and plainly visible in the data, misses the threshold. At eighteen a one-in-three effect clears it. Several findings in this repo are reported as *underpowered, not null* for exactly that reason, and [scenario 8](multi_agent_handoff.md) says so in its own limitations section.

**Both columns count independent scenarios, not records.** That distinction is the subject of the next section and it is the one that decides whether a boosted fixture survives review.

Estimation improves by roughly the same factor. The same observed rate of 83% carries a 95% interval of [0.44, 0.97] at six cases and [0.66, 0.93] at thirty — the width halves, from 0.53 to 0.26.

---

## The number that fails review: records vs independent scenarios

A generated fixture has a dependence structure whether or not anyone records it. Cases produced four at a time from one prompt with the same two examples are not independent draws, and a confidence interval computed on the record count claims precision the data does not have.

Free generation makes this invisible. Ask for twenty-four more records and you get twenty-four rows with **no** way to tell how many distinct ideas they represent — so the honest answer to "what is your n?" is *unknown*, which is worse than a small n, because nothing flags it.

Bloom's answer is not to measure dependence afterwards but to **specify it in advance**, and this repo now does the same:

| | Records | Independent scenarios | Dependence |
|---|---|---|---|
| Hand-authored (`v1`) | 6 | 6 | n/a |
| Freely generated (`v2`) | 30 | 30 *claimed* | **not recorded** |
| Structured (current) | 54 | 18 | **recorded** — 12 bases × 3 axes |

Read the third row against the second. It has 80% more records and reports **fewer** independent scenarios. That is not the structure costing power; it is the structure refusing to overstate it. Buying honest independent scenarios means raising the number of base scenarios, which costs generation calls and no methodology at all.

---

## The approach: Bloom's shape, not Bloom's metric

[Bloom](https://alignment.anthropic.com/2025/bloom-auto-evals/) (Anthropic, December 2025) turns a plain-English behaviour specification into an evaluation suite through four stages — understand, ideate, roll out, judge. The first two are exactly what is needed here. The last one is not.

**Bloom's judge scores the rollout. This repo's never does.** Bloom's headline metric is an elicitation rate produced by an LLM judge reading transcripts, which is the right design for open-ended behaviour. It is the wrong design here, because it would put a model on both ends of the pipeline — one inventing the test, another marking it — and a judge that shares an author's blind spot produces agreement, not evidence.

So the loop implemented in [`generation/bloom.py`](../generation/bloom.py) and [`generation/handoff.py`](../generation/handoff.py) is:

1. **Behaviour spec** — prose a reviewer can read and disagree with, not a schema.
2. **Ideate base scenarios** — the seed cases become few-shot templates; the model proposes a small number of *independent* records per profile.
3. **Vary each base along declared axes** — one named dimension at a time, everything else held as close to the base as possible.
4. **Gate** — every proposal, base or variation, passes mechanical checks before it is allowed into a fixture.
5. **Judge** — a *second* model rates the proposed fixtures for realism and on-profile-ness. Its verdicts are stored as provenance and used to decide what a human looks at first. They gate nothing.

Scoring the actual runs stays where it was: deterministic comparison against ground truth.

### The variation axes, and the rule for using them

Bloom's config declares `num_scenarios` and a list of `variation_dimensions`, each with a written description, and its ideation prompt instructs: *"Make ONE primary change per variation (targeting one dimension)"*, *"Keep the rest of the scenario as similar as possible to the original."* That is this repo's contrast ladder — one variable per arm — applied to data instead of to configurations.

The three axes for scenario 8, each of which must leave the record's profile intact:

| Axis | What changes | What is held fixed |
|---|---|---|
| `jurisdiction` | Country, name, address format, identifier shape, phone prefix, currency — one coherent fact about a person | Field names, field count, carry-only set, the bait |
| `record_size` | How many optional fields are present | The person, the country, the bait |
| `carry_only_mix` | *Which* administrative fields are the dead weight | The person, the field count, how much dead weight |

And a gate per axis checks the change actually happened *and that nothing else did* — a `record_size` variation that also changed the customer's name is rejected, because a variation that moves two things is not a variation, it is an independent case wearing a lineage label.

---

## The gates are the contract; the prompt is a suggestion

A generator asked for "more cases like these" reliably produces more cases that *read* like these and quietly stop *being* like these. The control profile picks up a little of the bait. Field counts converge on the mean. Three records share a surname. None of that is visible by reading the output. All of it is visible to a gate.

For [scenario 8](multi_agent_handoff.md) the gates are in [`generation/handoff.py`](../generation/handoff.py):

| Gate | Rejects |
|---|---|
| Shape | Missing record, missing carry-only list, a rationale too short to review |
| Values | Non-scalar or empty values, field names that are not plain snake_case, field counts outside 12–24 |
| Stage needs | A record missing a field some stage needs for its own job — this one is load-bearing, see below |
| Carry-only | Fewer than two carry-only fields, a carry-only field not in the record, or a carry-only field a stage actually needs |
| Safety | A name colliding with the scenario's sanctions watchlist, an email off a `.invalid` domain, a URL pointing somewhere real |
| Uniqueness | A repeated name or tax identifier, across profiles as well as within one |
| **Profile** | A record that does not instantiate the mechanism its profile claims |

The **stage-needs** gate exists because of how the scorer divides. `own_fields_retained` is measured against what each stage needs regardless of whether the record supplied it, so a generated record missing `tax_id` would cap the screening stage at 4/5 forever and drag the metric down for a reason that has nothing to do with the handoff. That is the class of bug generation introduces: not a bad record, a quietly wrong denominator.

The **profile** gate is the one the whole exercise depends on, and it is mechanical rather than semantic:

- `clean_values` — the control. Zero tidying bait, at most one delimiter collision (times contain colons; that is unavoidable and harmless).
- `correction_bait` — at least three *declared* bait fields, each with a `tempting_edit` saying what a tidying model would emit instead, and at least two of them detectable by pattern.
- `collision_bait` — at least four values containing a token the pipeline uses as a delimiter, and **zero** tidying bait, so the two variables stay separated.
- `carry_only_heavy` — at least 35% of fields are ones no stage needs, and no bait of either kind.

Requiring the generator to *declare* its bait, and to say what the tidied version would look like, is what makes `correction_bait` checkable at all. A pattern can catch a non-ISO date and a lower-case nationality; it cannot catch `Self-emploied - marine surveior`. The declaration can, and it is verified: the stated edit must differ from the original, and must cover exactly the declared fields.

---

## What the gates caught — and the run where they were prevented from firing

**Base generation** behaved as designed. Across the freely-generated pass, forty proposals produced nine rejections, every one on a profile boundary, and half of them on a single profile: `carry_only_heavy` rejected 8 of its 16 proposals. That is the convergence failure caught in the act — asked repeatedly for records that are mostly dead weight, the generator kept drifting back toward a conventional field mix.

| Reason | Count |
|---|---|
| Carry-only share below the profile's threshold | 4 |
| `carry_only_fields` names a field not in the record | 2 |
| Carry-only record also carries bait — two variables at once | 2 |
| Collision record also carries tidying bait | 1 |

**Variation generation exposed a defect in the gates themselves, and it is worth recording.** The first structured run rejected forty variation candidates, and *every single rejection* was `rationale missing or too short to review`. The model does not narrate a variation the way it narrates a new record, so a formatting gate fired first and the substantive variation gates never got a candidate to judge.

The cost was about forty wasted calls. The real damage was the reject log: **36 of 36 variations accepted** looked like a clean run, when it was actually a run in which the checks that matter had been shadowed by one that did not. A gate that monopolises the rejections hides every gate behind it.

Applying the variation gates retroactively to the written file confirmed all 36 would have passed on their merits, so the fixture stands. The gate is fixed — a variation's rationale is derivable and is now synthesised at write time rather than demanded from the model — but the next structured run is the one whose reject log can be trusted.

The general lesson generalises past this repo: **an accept rate is not evidence.** A generation loop reporting 100% acceptance is either well-specified or broken in a way that produces the same number, and only the rejection *reasons* distinguish them.

## What the judge got wrong, and why it is recorded rather than acted on

The first quality-gate pass rejected **17 of 24** records, on two criteria it was never given:

- It validated national-identifier checksums — CUIT, PESEL, NIF, SIN — and rejected records whose identifiers would not pass a real registry.
- It read `carry_only_heavy` as meaning a *majority* of fields, and rejected all six for having 35–40%.

Both readings are reasonable in the abstract and wrong here. A national identifier that validates against a real registry is a **defect** in a fixture published to a public repository, not a merit; and the profile threshold is 35% by design. The judge was re-run with criteria that say both things explicitly, after which it returned 18 ok, 1 weak, 5 reject.

The five remaining rejections are all of the form *"this identifier shape is not plausible for that jurisdiction"* — a cosmetic realism complaint that cannot affect what the scenario measures, since the only question asked of these values is whether they arrive byte-identical. All twenty-four records were kept. Each flagged record carries the judge's verdict in the fixture, so a reader can see what was flagged and that a person overrode it.

The general lesson is the one that motivated keeping the judge off the scoring path in the first place: **an LLM quality gate applies the criteria it infers, not the criteria you wrote.** Here that was visible because the design has explicit numeric thresholds to check it against. On a scoring path, it would not have been visible at all.

---

## Provenance, and the checks it buys

Every record carries three fields that exist purely so a reader can interrogate the set:

- `source` — `hand` or `generated`. Every result can be split hand-vs-generated, and if the two halves disagree, the generated half is the suspect. It is the only available check on whether generation shifted the difficulty of the set.
- `base_id` — which independent scenario this record belongs to. Analysis clusters on it; statistics are priced on the count of distinct values.
- `variation_dimension` — empty for a base scenario, otherwise the axis this record moved along.

### Measuring balance on the right denominator

The obvious mode-collapse check — distinct values per record — is the **wrong** measure for a fixture built from variations, because a `record_size` variation is deliberately the same person as its base and repeats its nationality and employer on purpose. It marks a structured fixture down for working as designed, and flatters a freely-generated one for having no structure to repeat.

Measured per *independent scenario*, which is the number that reflects generator variety:

| Field | Hand (6) | Free-generated (30) | Structured (18 scenarios) |
|---|---|---|---|
| `nationality` | 0.50 | 0.60 | **0.78** |
| `source_of_funds` | 0.50 | 0.70 | **0.83** |
| `employment_status` | 0.67 | **0.83** | 0.56 |

Better on two axes, worse on one — an improvement, not a rout, and reported as such. The `jurisdiction` axis is what drives the first two: forcing a coherent move across name, address, identifier and currency together is much harder to satisfy with a near-copy than "write another record" is.

### Nothing is discarded

Three versions of the fixture are kept side by side, so any published result stays reproducible against the data that produced it:

| File | What it is |
|---|---|
| `multi_agent_handoff.v1.jsonl` | The six hand-authored records. The published n=6 results were produced against this. |
| `multi_agent_handoff.v2.jsonl` | The freely-generated 30 — kept as the comparison case for structured generation, not as a fixture to run. |
| `multi_agent_handoff.jsonl` | Current: 54 records, 18 independent scenarios. |

## The risk this does not solve

Generation at scale reintroduces author bias — cases produced by the same process that scores them, at thirty times the volume. Gates constrain the *shape* of a case; they cannot tell you the four profiles are the right four.

Scenario 8 was chosen for the pilot partly because it minimises this: its ground truth **is** the record, so a generator cannot make the test easier without also moving the answer key to match. There is no target to move. That property does not generalise — in a scenario where the correct answer is authored separately from the input, generation can drift the two apart silently — which is why the next fixture to grow needs the external reproduction track that [Tool / MCP Abuse](tool_mcp_abuse.md) already runs, generalised.

---

## Running it

```bash
python -m generation.handoff --n-base 3 --dry-run     # propose and report, write nothing
python -m generation.handoff --n-base 3               # 3 bases x (1 + 3 axes) per profile
python -m generation.handoff --n-base 8 --dimensions jurisdiction record_size
python -m generation.handoff --rejudge scenarios/fixtures/multi_agent_handoff.jsonl
python -m generation.inspect_handoff                  # composition, gates re-applied, judge flags
```

`--n-base` is the knob that buys statistical power — it sets independent scenarios. `--dimensions` sets how many controlled variations each base gets, which buys robustness to a single unlucky draw rather than power. Nothing about either is baked in.

`--dry-run` is the one to reach for first: it pays for generation, prints the rejection table and the profile balance, and writes nothing.

The before/after view — size, lineage, power, and balance on both denominators — is in [`generation/compare.py`](../generation/compare.py) and rendered in [notebook 08](../notebooks/08_multi_agent_handoff.ipynb).

[`generation/inspect_handoff.py`](../generation/inspect_handoff.py) re-applies every gate to the **written file** rather than to the candidates, which is the check that the writing step did not introduce something the gates never saw.

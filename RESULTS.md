# Measured results

These numbers come from running the repo's own pattern code against a real
model: Google Gemini 3.1 Flash-Lite, reached through its OpenAI-compatible
endpoint with no change to `agentic_patterns` (the same `Provider` seam that
drives the offline mock). Each benchmark asks one question: does the technique
this repo implements change the outcome on a task with real ground truth.

The same suite also ran against a second model from a different family, Claude
Haiku 4.5, with no code change. That two-model comparison is the section right
after the summary, and it is the honest answer to "did you just pick one model."

What this is: a check that the implementations work against a live model and
that the upgrades have the effect the research predicts, on small purpose-built
task sets (N is stated per benchmark). What this is not: a leaderboard result
or a reproduction of any paper's headline number. Ground truth is stated,
every per-task outcome is recorded under `benchmarks/results/*.json`, and the
whole suite is reproducible with `GEMINI_KEY=... python3 -m benchmarks.run_all --live`.
The decision-model benchmark is the one exception: it also calls TypeSafe's
Jev, needs a second key, and runs on its own (see its section).

Total cost to produce every Gemini number below: about **$0.035** on Gemini
3.1 Flash-Lite, on a cold run, plus under a tenth of a cent of Jev calls for
the decision-model section. Runs are cached under `benchmarks/.cache/`
(gitignored), so a re-run reproduces the same numbers for about a cent (only
the ReAct tool-loop, whose message sequence is not perfectly deterministic at
temperature 0, re-calls a few times).

## Summary

| Benchmark                              | N  | Result                                                   | What it shows                                                        |
| -------------------------------------- | -- | -------------------------------------------------------- | -------------------------------------------------------------------- |
| [ReAct](patterns/react/)               | 15 | direct 0.00, react **0.73**, react+verify 0.67           | tool use turns a total failure into a mostly solved task             |
| [Routing](patterns/routing/)           | 24 | semantic **0.96**, classifier 0.88, always-strong 0.50   | a router matches most oracle choices at about half the cost          |
| [RAG](patterns/rag/)                   | 30 | dense 0.93, hybrid 0.90, +rerank **1.00** (hit@1)        | reranking recovers every miss; naive fusion can hurt strong dense    |
| [Evaluation](patterns/evaluation/)     | 20 | accuracy **0.95**, kappa 0.90, position-consistency 1.00 | an aligned judge agrees strongly with humans and shows no order bias |
| [Decision judge](patterns/evaluation/) | 32 | Jev 0.91, LLM **0.97**, Jev-then-LLM cascade 0.94        | the cascade settles 75% of items without the LLM, at 38% of its cost |
| [Reflection](patterns/reflection/)     | 14 | one-shot 1.00, reflection 1.00                           | ceiling: the model needed no correction on these tasks (see note)    |

## Two models: Gemini 3.1 Flash-Lite and Claude Haiku 4.5

The same benchmark code ran against a second model from a different family, Claude
Haiku 4.5, with no change to the library. The `Provider` seam switches from the
OpenAI-compatible endpoint to the Anthropic Messages API. Retrieval variants that
use embeddings (RAG dense and hybrid, routing semantic) share the same Gemini
embeddings across both runs, so they are identical by construction; only the
variants that call the chat model vary by model.

| Benchmark and variant     | Gemini 3.1 Flash-Lite | Claude Haiku 4.5         |
| ------------------------- | --------------------- | ------------------------ |
| RAG dense (hit@1)         | 0.93                  | 0.93 (shared embeddings) |
| RAG hybrid                | 0.90                  | 0.90 (shared embeddings) |
| RAG hybrid + rerank       | 1.00                  | 1.00                     |
| Routing semantic          | 0.96                  | 0.96 (shared embeddings) |
| Routing LLM classifier    | 0.88                  | 1.00                     |
| ReAct direct              | 0.00                  | 0.00                     |
| ReAct loop                | 0.73                  | 0.40                     |
| ReAct loop + verify       | 0.67                  | 0.13 (see note)          |
| Reflection one-shot       | 1.00                  | 1.00                     |
| Reflection loop           | 1.00                  | 1.00                     |
| Evaluation judge accuracy | 0.95                  | 0.85                     |
| Evaluation Cohen's kappa  | 0.90                  | 0.70                     |

What the second model shows:

- No model wins everything. Gemini is stronger on the multi-hop ReAct loop and on
  judge reliability; Haiku classifies routing tiers perfectly where Gemini missed a
  few. That spread is the honest answer to "did you just cherry-pick one model."
- The reflection ceiling holds across both families. Two different models each solved
  all 14 code tasks on the first attempt, so the reflection null is not a quirk of one
  model. Reflection helps a model that fails, and neither of these models failed enough
  on these tasks to need it.
- Haiku is genuinely worse at the two-hop tool-use loop here (0.40 versus 0.73): it more
  often gives up or chains the wrong lookup on the invented knowledge base.
- The ReAct-plus-verify number for Haiku (0.13) is not a clean measure of verification.
  Eight of 15 tasks ran out of iterations and three more hit the cap on verifier
  rejections. The verifier ran 14 times and rejected 10 answers; 5 of those 10 were
  answers the grader counts as right. Four of the eight iteration stops had no verifier
  call at all, so the extra verify call is not what exhausted them. The larger cause is
  in the loop itself: Haiku often writes its own "Observation:" lines inside a reply, and
  the action regex in `patterns/react/parser.py` is greedy, so that invented text lands
  in the search argument and in the trajectory the verifier reads. Reported as measured;
  see the correction note under the ReAct section.
- The Haiku sweep cost $0.35, about ten times the Gemini sweep, almost all of it the
  ReAct loops running longer. Haiku's list price is 4x Gemini Flash-Lite's on input and
  3.3x on output.

Per-model provenance: `benchmarks/results/` (Gemini) and `benchmarks/results/haiku/` (Haiku).

## ReAct: reasoning and acting beats a single call

Fifteen two-hop questions over an invented knowledge base (fictional rivers,
countries, capitals), so the model cannot answer from memory and must chain a
`search` then a `lookup`. Ground truth is the gold answer string.

- direct (one completion, no tools): **0.000**
- react (the text-parsing loop, `run_react`): **0.733**
- react + verify (verify-before-finish gate): **0.667**

The tool-using loop takes a task the model never solves on its own and
solves it 11 times in 15. The verify gate did not help here: it scored one task
lower.

### Correction (November 2026)

An earlier version of this section said the verify gate lost a task because its
extra model call eats into the fixed iteration budget. Replaying the cached run
step by step shows that is wrong for Gemini. The verifier ran 11 times and
accepted all 11 answers, so it never cost the loop a step. The two variants
differ by one sentence in the system prompt, and their searches drifted apart
(verify lost t03 and t14, and won t02). With N=15 and one run each, a one-task
gap is noise.

Most ReAct failures here come from the benchmark's own `search` tool, which
matches by substring: "Lake Azurine" misses the key "azurine lake". Across both
Gemini variants, 64 of 125 searches returned nothing, and all 8 budget stops
spent at least 3 of their 6 steps on empty searches.

Task t12 also had the wrong gold answer. The question asks for a country and the
gold was the capital, "Northarrow". That scored every correct "Grendale" from
the ReAct variants as wrong and passed a direct reply that only repeated the
word "Northarrow". The task is fixed in `benchmarks/bench_react.py`, and the
stored answers under `benchmarks/results/` were regraded with the corrected
gold. No model call was repeated. Every ReAct number in this file is the
regraded one:

| Variant        | Gemini, as first graded | Gemini, regraded | Haiku, as first graded | Haiku, regraded |
| -------------- | ----------------------- | ---------------- | ---------------------- | --------------- |
| direct         | 1/15 (0.07)             | 0/15 (0.00)      | 1/15 (0.07)            | 0/15 (0.00)     |
| react          | 10/15 (0.67)            | 11/15 (0.73)     | 5/15 (0.33)            | 6/15 (0.40)     |
| react + verify | 9/15 (0.60)             | 10/15 (0.67)     | 1/15 (0.07)            | 2/15 (0.13)     |

Nothing has been rerun with a fixed search tool or parser, so there is no
measured score for those changes yet.

## Routing: match the strong model's choices for half the cost

Twenty-four prompts hand-labeled as needing a cheap model or a strong one.
Metric is routing accuracy against those labels, plus the projected answer cost
of each router's tier choices (priced from the model rate card, not by actually
answering every task on the strong model).

- semantic router (embedding nearest-centroid): **0.958**
- LLM-classifier router: 0.875
- always-strong baseline: 0.500

A router that sends only the hard prompts to the strong model kept accuracy
near the oracle while cutting projected answer cost roughly in half against
sending everything to the strong model. This is the routing pattern's whole
argument, measured.

## RAG: reranking recovers the hard retrievals

A 28-passage corpus with keyword-collision distractors and 30 questions, half
of them paraphrased so the answer passage shares little vocabulary with the
question. Dense retrieval uses real Gemini embeddings. Metric is hit@1 (the
gold passage ranked first).

- dense: **0.933**
- hybrid (BM25 + dense, reciprocal rank fusion): 0.900
- hybrid + LLM rerank: **1.000**

Two honest findings. Reranking an over-fetched shortlist recovered every
first-rank miss and reached a perfect hit@1. And adding BM25 fusion to strong
dense embeddings slightly lowered hit@1 on this set (see the correction below
for why). Hybrid is not always better, and the reranker is what earns the top
result.

### Correction (December 2026)

An earlier version of this section said the fusion lost a question because "the
lexical signal pulls keyword-collision distractors up the list." Replaying the
run offline from the embedding cache (all 30 dense and hybrid lists match the
stored results, no API calls) shows that is wrong. Dense and hybrid disagree on
first place for one question, q02, and the passage that beat the gold there is
`retries#3`, which is not one of the eight planted distractors. It won BM25's
first place on two function words, "if" and "off", each of which appears in one
of the 28 passages and so gets the highest IDF the corpus allows. The gold
passage ranks 19th in BM25, outside its top 8.

The fusion could not recover it. With k = 60 and 8 candidates per list, a chunk
present in both lists always outranks a chunk present in only one, so the fused
list is two tiers. No value of k changes the q02 result (both chunks hold a first
place in one list), fetching 16 or all 28 candidates leaves hybrid at 27/30, and
removing scikit-learn's English stopwords leaves hybrid at 27/30 (another
once-only word, "changes", takes over). Across all 30 questions a planted
distractor took BM25's first place once (q07) and hybrid's first place never.
The reranker reads the hybrid top 8, which held the gold on all 30 questions.

## Evaluation: a judge is only as good as the question you ask it

Twenty question-and-answer items, each hand-labeled good or bad, where a good
answer is correct and on-topic and a bad one is wrong or off-topic. Metrics are
the judge's accuracy against the human labels, chance-corrected agreement
(Cohen's kappa), and position consistency from a pairwise order swap.

- accuracy: **0.950**
- Cohen's kappa: **0.900**
- position consistency: 1.000

This benchmark also caught its own bug. The first version scored 0.60 accuracy
with kappa 0.20, and every error was the judge marking a correct answer bad. The
cause was a rubric mismatch: the pointwise judge was grading customer-support
polish and penalized a correct but terse answer ("Paris.") for offering no next
step, while the human labels graded correctness. Aligning the judge's criterion
with what the labels measure moved accuracy to 0.95 and kappa to 0.90. The
lesson is the evaluation pattern's own: a judge that measures the wrong thing
looks unreliable, and the fix is the question, not the model.

## Decision-model judge: Jev alone and in a cascade

TypeSafe's Jev (`jev-1.13.0`) is a decision model: it reads a state and a
yes/no question and returns P(yes) with no generated text.
`benchmarks/bench_decision_judge.py` runs `decision_judge.py` against the live
Jev API on the evaluation benchmark's 20 labeled answers plus 12 new ones whose
check takes a computation or a short deduction (17 x 23, the bat-and-ball
question, whether 221 is prime, clock arithmetic, a hexagon's angle sum, a
syllogism), 6 right and 6 wrong. Neither judge sees a reference answer. The
LLM baseline is the same Gemini correctness judge as above, run on every item.

| N=32                          | Jev at 0.5  | Gemini judge | Cascade, tau=0.9 |
| ----------------------------- | ----------- | ------------ | ---------------- |
| accuracy                      | 0.906       | **0.969**    | 0.938            |
| factual (20) / reasoning (12) | 0.90 / 0.92 | 0.95 / 1.00  | 0.90 / 1.00      |
| items settled without the LLM | 32          | 0            | 24 (75%)         |
| cost                          | $0.0004     | $0.0047      | $0.0018          |

Jev's calibration over the 32: AUROC **0.969**, Brier 0.079, ECE 0.093. A
cutoff tuned on half the question pairs and scored on the other half (2-fold
cross-fit, fold cutoffs 0.65 and 0.85) gave 0.875, one item worse than the
default 0.5, and on the 12-item reasoning slice alone 0.75 against 0.92. Jev is
already close to right at 0.5 here, so tuning on 16 items mostly fit noise,
unlike the RAGTruth case Arize reports where tuning on a larger held-out set
moved Jev from 76% to 87%. Tune a cutoff only on enough labels to trust it.

What the cascade did, item by item. Jev was wrong three times. Two of those
were unsure (0.60 on a wrong "subscriptions cannot be cancelled", 0.82 on a
hexagon angle sum of 540 degrees) and escalated, and Gemini fixed both. The
third was confident: 0.96 on "We only accept cash delivered in person" as an
answer about payment methods, so it was never escalated and the cascade kept
the error. Escalation also cost one: Jev correctly leaned fail (0.48) on "I
don't have any information about that." for an order-status question, and
Gemini, its fallback, passed it. Net, the cascade lands between the two
judges, at 38% of the LLM-only cost.

Jev is not deterministic across calls, so the benchmark asks every item
twice and records both samples (`jev_p_yes`, `jev_p_yes_sample_2` in
`benchmarks/results/bench_decision_judge.json`). The second sample changed no
pass/fail verdict at 0.5 (test-retest 1.00), moved probabilities by at most
0.08, flipped no accept-or-escalate decision at tau=0.9, and left cascade
accuracy at 0.938. An earlier exploratory run, not in the committed JSON, had
the hexagon item at 0.94 instead of 0.82: accepted rather than escalated, which
kept Jev's error and put the cascade at 0.906. Items near the threshold can
land on either side, so a cascade's accuracy is a distribution, not a number.

The reasoning slice is short and easy (one-line arithmetic, well-known
puzzles), so Jev's 11 of 12 there is not evidence against Li et al.'s finding
that decision models lose ground on math and logic; it is too small and too
simple to test it. Reproduce with `TYPESAFE_API_KEY=... GEMINI_KEY=... python3
-m benchmarks.bench_decision_judge --live` (Jev cost: 9,696 input tokens per
sample at $0.042 per million, output free; the costs in the table are priced
from recorded token counts, so a cached re-run reports the same figures).

## Reflection: a ceiling result, reported as-is

Fourteen code-generation tasks graded by real unit tests run in an isolated
subprocess (edit distance, a wildcard matcher, a full valid-number validator,
atoi with 32-bit clamping, fraction-to-decimal with recurring digits, and
similar). The reflection variant feeds failing tests back as a critique and
refines, up to two rounds.

- one-shot: **1.000**
- reflection: **1.000**

Gemini 3.1 Flash-Lite solved all fourteen tasks on the first attempt, so the
reflection loop had nothing to correct. This is an honest ceiling, reported
rather than hidden: the loop demonstrably fixes failures when they occur (the
offline harness recovers a scripted 50 percent one-shot rate to 93 percent), but
this model on these tasks produced no first-attempt failures for it to work on.
Reflection's value shows on tasks a model gets wrong, and a capable model on
well-specified algorithmic tasks is not that case. Two rounds of honest task
hardening did not change this, and manufacturing failures by escalating
difficulty further would not have been an honest measurement.

## Honesty notes

- Task sets are small and purpose-built to isolate one variable each. They show
  direction and effect, not a population estimate.
- The invented knowledge base for ReAct and the distractor corpus for RAG are
  deliberate: they stop the model from answering from training memory, so the
  retrieval and tool-use effects are real rather than recalled.
- Every per-task outcome is in `benchmarks/results/*.json` for inspection. The
  files keep final answers and verdicts. They do not keep the judge's reasoning
  text or the step-by-step ReAct trajectories.
- The decision-model benchmark calls TypeSafe's Jev, which has no temperature
  setting and returns slightly different probabilities across calls; its
  section reports two samples per item. It runs separately from `run_all`
  because it needs a second API key.
- Numbers were produced with Gemini 3.1 Flash-Lite at temperature 0. The
  provider layer is cached so the reported numbers reproduce exactly.

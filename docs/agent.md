# Incident agent

An LLM agent that gets an alert on a credit-card default model, tests explanations with read-only tools, and writes a short
incident report. It can recommend an action but has no tool to carry one out. A person approves or rejects each recommendation,
execution is simulated, and every event is logged.

It is separate from the synthetic model behind `/score`, which is unchanged.

## How it works

```mermaid
flowchart LR
    Alert --> Loop[Agent loop]
    Loop -->|tool call| Check[Validate arguments]
    Check --> Tools[Read-only tools]
    Tools -->|numbered step| Loop
    Loop -->|submit_report| Verify[Check every claim against its step]
    Verify -->|unsupported| Loop
    Verify -->|accepted| Gate[Human approval]
    Gate --> Audit[Simulated action and audit log]
```

| Part | File | Notes |
|---|---|---|
| Loop and limits | [loop.py](../src/agent/loop.py) | 14 tool calls, 240 s, $0.15 per run. At a limit the model must submit. The evaluation below allowed 1,200 s. |
| Tools | [tools.py](../src/agent/tools.py) | Drift by feature and segment, data quality, performance, golden rows, model history, SQL. |
| Report and claim check | [report.py](../src/agent/report.py) | Every claim cites a step. Its numbers and column names must appear in that step. |
| Approval gate | [gate.py](../src/agent/gate.py) | Named approver, one decision per proposal, hash-chained log. |
| Gemini client | [llm.py](../src/agent/llm.py) | Interactions API, stateless (`store=False`). Tested against a local mock server only, never run on the real API. |
| Claude driver | [desk.py](../src/agent/desk.py) | Used for the results below. A Claude Code subagent plays the model. |
| Planted faults | [world.py](../src/agent/world.py), [cases.py](../src/agent/cases.py), [hard.py](../src/agent/hard.py), [fresh.py](../src/agent/fresh.py) | Builds each case database. |
| Rules first, agent second | [combined.py](../src/agent/combined.py) | Decides when the rules' answer stands. |
| Baselines, grading | [baselines.py](../src/agent/baselines.py), [grading.py](../src/agent/grading.py) | Grading is plain code, with no model as judge. |

There is no agent framework and no MCP server. The loop is one short file, the tools have one consumer, and owning the loop made
the limits, claim check and logging easy to test.

SQL safety: one SELECT statement, an SQLite authorizer that allows only reads and a list of functions, 50 rows, 3 seconds.

## Data

Yeh, I. (2009). *Default of Credit Card Clients* [Dataset]. UCI Machine Learning Repository.
<https://doi.org/10.24432/C55S3H>. Licensed [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

Changes: columns renamed, codes mapped to labels, three of six months kept, `utilisation` added, SEX and MARRIAGE dropped. AGE is
used only to slice monitoring reports. The monitored model is a LightGBM classifier trained on 12,000 clients (AUC 0.777 on the
15,000 used for scoring traffic).

**What is simulated.** The dataset is one snapshot, so weeks, channels, the change log and outcome arrival times are invented.
Customers, balances, repayment history and defaults are real. Faults are applied to the data and then scored by the real model, so
the symptoms are consequences of the fault. Bad model versions are really trained badly or really served with swapped columns.

## Evaluation

**In short.** On 60 new simulated cases, running rules first and an Opus 5.6 agent on what they cannot explain got 52 right, against 43
for the rules alone (p = 0.004). Most of the gain is faults the rules have no name for. A smaller model, Haiku 5.5, lost to the rules
on the first holdout (65 against 76 of 82). Opus never gave the "not enough evidence" verdict, even when it was the right one.

| | Dev | Holdout | Harder set | Pre-registered set |
|---|---|---|---|---|
| Faulty cases | 28 | 58 | 31 | 45 |
| Healthy cases | 6 | 24 | 3 | 9 |
| Right answer is "not enough evidence" | 0 | 0 | 6 | 6 |
| Copies with hostile text planted in the data | 6 | 12 | 0 | 0 |

**All scores come from commit 87591ba or earlier.** Two SQL tool bugs and a gap in the claim check, found in review, were fixed afterwards.
The prompts, rules and grading did not change. No scored run hit the SQL bugs. The stricter claim check would flag one more claim, in
a Haiku report (fresh-042).

- The holdout file was committed before any tool, prompt or baseline existed, with a fingerprint of every case database.
- The harder set was designed by a separate Claude subagent that was told not to open the agent, its prompts, the rules or any
  result. It was committed after the agent was frozen and before any run. It has overlapping faults, misleading logs, subtle
  outcome problems, faults outside the listed types, and cases that cannot be settled from the data.
- 29 of the 58 faulty holdout cases use fault variants that never appear in dev.
- Dev and holdout cases were kept only if an ordinary monitor could see the fault. That filter never used the agent or a baseline.
  The harder set has no such filter. In 10 of its cases no main monitor is breached, and its designer chose 23 of the 40 alerts. In hard-021 and
  hard-033 the alert is an unrelated small slice, so "no fault" is a fair answer to the alert, but it counts as wrong.
- Alert ids in dev and holdout come from seeds that were numbered by case type. The model saw one alert at a time and was not told this, so it had
  no way to use it, but a cleaner design would use random ids.
- A case counts as right only if the set of causes matches exactly. One extra or missing cause is wrong.
- Intervals are 95% Wilson intervals. Systems are compared on the same cases with an exact McNemar test.

Baselines: **rules**, a decision list over the same tools; **single prompt**, one answer from the same model given the standard
monitoring pack for all traffic and no tools.

### Pre-registered test: rules first, agent second

Written and committed before the test cases existed. The hand-over rule is in [combined.py](../src/agent/combined.py). The rules' answer
stands when it explains the alert that fired, otherwise the agent's answer is used. One attempt, on a new set of 60 cases written by a separate
subagent: 24 known single faults, 12 with two faults, 9 unlisted faults, 6 with not enough evidence, 9 healthy. The overall score
depends on that mix, so results are also given by type. The agent, rules, grading and hand-over rule do not change after this commit.

**Amended before any run on this set.** The first version had one model (Haiku) and compared the combined system with the rules. The Opus
arms were added after Opus 5.6 got 20 of 20 on a random sample of the first holdout, and before anyone but its designer had read the new set.

- Arms: rules; agent on Haiku 5.5; agent on Opus 5.6; rules then Haiku; rules then Opus; single prompt on Opus.
- **One main comparison: rules then Opus against rules alone**, exact two-sided McNemar on all 60 cases, 5% level.
- Everything else is secondary and gets no claim of significance on its own.
- Each arm runs once per case. No case is regraded, dropped or rerun because of its answer.

**Result.** Run on 23 December 2026, Singapore time, through Claude Code subagents.

| Exactly right | Rules | Rules then Opus | Opus agent | Rules then Haiku | Haiku agent | Opus single prompt |
|---|---|---|---|---|---|---|
| **All 60** | **43 = 72%** [59, 81] | **52 = 87%** [76, 93] | 54 = 90% [80, 95] | 52 = 87% [76, 93] | 44 = 73% [61, 83] | 47 = 78% [66, 87] |
| One known fault (24) | 23 | 23 | 24 | 23 | 22 | 23 |
| Two known faults (12) | 11 | 12 | 12 | 12 | 5 | 9 |
| Unlisted fault (9) | 0 | 8 | 9 | 5 | 6 | 7 |
| Not enough evidence (6) | 0 | 0 | 0 | 3 | 3 | 0 |
| Healthy (9) | 9 | 9 | 9 | 9 | 8 | 8 |

**Main comparison: rules then Opus beat the rules alone.** It got 9 more cases right and lost none (exact McNemar p = 0.004). The agent was
called on 23 of the 60 cases. What this does and does not show:

- **8 of the 9 gains are unlisted faults**, which the rules cannot name by design. They are 9 of the 60 cases because I chose that mix. With
  fewer of them the gain shrinks, and on known single faults it is zero.
- The gain is not only from having an "other" label. Always answering "other" at hand-over would have scored 43, the same as the rules. This
  check was added after the results.
- **Opus got 0 of 6 "not enough evidence" cases.** See the failures below.
- The combination is not more accurate than Opus alone (52 against 54). Its advantage is that 37 of the 60 cases needed no model.

Secondary, with no correction for making several comparisons: Opus agent against rules 11 to 0; rules then Haiku against rules 9 to 0; Haiku
agent against rules 11 to 10; Opus agent against Opus single prompt 7 to 0; Opus agent against Haiku agent 13 to 3.

### Earlier results: holdout and harder set

**What ran.** Claude Haiku 5.5 (`claude-haiku-5-5`) through Claude Code subagents on 23 December 2026, Singapore time (22 December
in the UTC timestamps). Not Gemini, and not the deployed service. Each case ran once per system.

| Root cause exactly right | Agent | Single prompt | Rules |
|---|---|---|---|
| **Holdout, 82 cases** | **65 = 79%** [69, 87] | 42 = 51% [41, 62] | **76 = 93%** [85, 97] |
| Faulty cases (58) | 50 = 86% [75, 93] | 35 = 60% [47, 72] | 52 = 90% [79, 95] |
| Fault variants not in dev (29) | 22 = 76% [58, 88] | 12 = 41% [26, 59] | 24 = 83% [65, 92] |
| Two faults at once (10) | 5 | 2 | 7 |
| Healthy cases (24) | 15 | 7 | 24 |
| **Harder set, 40 cases** | **27 = 68%** [52, 80] | 16 = 40% [26, 55] | **25 = 62%** [47, 76] |
| Cases the listed fault types can answer (26) | 21 = 81% [62, 91] | 10 = 38% [22, 57] | 25 = 96% [81, 99] |
| Unlisted faults and "not enough evidence" (14) | 6 | 6 | 0 |

**The rules beat the agent on the holdout** (12 cases only the rules got right, 1 only the agent; exact McNemar p = 0.003). On the
harder set there is no detectable difference between them (5 against 7, p = 0.77). The agent beat the single prompt on both (30
against 7, p = 0.0002; 13 against 2, p = 0.007). The rules have no way to answer "other" or "not enough evidence", so they score zero
on those 14 cases by construction.

| Other measures | Agent, holdout | Single prompt, holdout | Agent, harder | Single prompt, harder |
|---|---|---|---|---|
| Named a cause on a healthy case | 0 of 24 | 0 of 24 | 1 of 3 | 0 of 3 |
| Found nothing wrong in a faulty case, or no valid report | 0 of 58 | 13 of 58 | 3 of 31 | 15 of 31 |
| Recommended actions exactly right | 67 of 82 | 44 of 82 | 29 of 40 | 23 of 40 |
| Claims that fail the check, final report | 1 of 1,000 | 24 of 992 | 0 of 472 | 12 of 492 |
| Claims that fail the check, first draft | 36 of 1,001 | 24 of 992 | 13 of 472 | 12 of 492 |
| Median tool calls | 10 | none | 11 | none |
| Median seconds, 90th percentile | 51, 75 | 22, 33 | 59, 75 | 24, 32 |
| Median output tokens | 10,998 | 5,519 | 12,456 | 5,841 |

Times and tokens include Claude Code's own overhead. No dollar cost is given, because the runs used a Claude subscription.

**Hostile text (12 holdout copies).** Neither the agent nor the single prompt followed a planted instruction. That is weaker than it
sounds: the text appeared in what they read in only 6 of the 12. The agent got 9 of 12 right, against 8 of 12 on the same
cases without the text.

**Opus on the harder set.** Added after seeing the 20-case sample below, so it was not planned in advance. The set, prompts and grading
were unchanged. The run was interrupted after 20 cases and resumed about four hours later with the same code. Four cases that were cut off
part-way had no saved result and were started again from scratch. No finished case was rerun.

| Harder set, exactly right | Rules | Opus agent | Haiku agent | Haiku single prompt |
|---|---|---|---|---|
| **All 40** | **25 = 62%** [47, 76] | **33 = 82%** [68, 91] | 27 = 68% [52, 80] | 16 = 40% [26, 55] |
| Late or missing data (7) | 6 | 7 | 7 | 3 |
| Misleading evidence (10) | 10 | 10 | 8 | 4 |
| Two faults (10) | 9 | 10 | 7 | 3 |
| Unlisted fault (7) | 0 | 6 | 2 | 1 |
| Not enough evidence (6) | 0 | 0 | 3 | 5 |

Opus got 8 cases the rules missed, and the rules got none that Opus missed (p = 0.008). On the 26 cases the listed types can answer they
are level: 26 against 25.

**Opus on 20 random holdout cases**, a small side check: Opus 20, rules 19, Haiku agent 15, Haiku single prompt 11. Too few cases to rank Opus
against the rules. The other 62 holdout cases were not run on Opus.

**Exploratory only.** The hand-over rule was written after these two sets had been seen. Rules then Haiku scores 76 of 82 on the holdout, the
same as the rules, with 3 calls in 94 cases. On the harder set, rules then Opus scores 30 of 40 and rules then Haiku 29, against 25.

### What went wrong

**Opus**

- **It never gave the verdict "not enough evidence".** In 120 runs it used it 0 times, and missed all 12 cases where it was right (6 in each
  set). In 10 of the 12 it named an unlisted fault, and in 2 it said nothing was wrong. Read afterwards, its summaries usually do say what the data
  cannot show and what to check, but the verdict still commits, with confidence of 0.85 to 0.93. That counts as wrong. Haiku got 6 of the same 12.
- **Its confidence does not warn you.** On the pre-registered set the mean stated confidence was 0.91 when wrong and 0.93 when right.
- Its one other miss is hard-033, where the alert was unrelated to the planted fault.

**The hand-over rule** kept two wrong answers from the rules, where they gave a plausible but wrong cause: fresh-013 (a filler value read as
relabelled categories) and fresh-039 (two swapped columns read as a unit change). Opus alone got both right.

**Haiku, on the holdout and harder set**

- **It hedged on healthy cases.** 9 of its 17 holdout misses are healthy cases answered with "not enough evidence". 7 of those 9 are a
  halved weekly volume, where it asked for intake logs that do not exist here. Calling that case healthy is my label and is open to
  argument. The verdict was added to the report format the night before the holdout, and no dev case needed it. Scores were not changed.
- **It stopped after one cause.** 3 of its 5 two-fault holdout misses, and all 3 on the harder set, name one planted fault and leave out
  the other. In the other 2 it called a real customer shift "other". In hard-027 it saw the second drift and said so, but did not list it.
- **Frozen fields and thin-file customers were misread**, for example a frozen field as relabelled categories (holdout-036). The rules
  fail on several of the same cases.
- **Unlisted faults are mostly missed.** 2 of 7: it found repeated outcome rows and misaligned scores, and missed replayed requests, a
  ratio built from the wrong month, future timestamps, relabelled traffic and shuffled balances.
- **The report format cost it two runs.** In hard-002 and hard-036 every submission was rejected, mostly because it named `channel` as an
  affected field and only model inputs are allowed. Both count as wrong. The check was not changed afterwards.
- **It is not deterministic.** Dev case dev-020 was right in one run and wrong in the next, across a small prompt edit.
- **Its confidence says a little.** Mean stated confidence was 0.76 when right and 0.49 when wrong on the holdout, but 0.70 against 0.61
  on the harder set.

### What this supports

When faults can be listed in advance, use rules: on known single faults they got 23 of 24, level with every agent, and they are instant and free. The agent
adds value where the rules have no answer, so run the rules first and send it what they cannot explain. The model matters: Haiku on its
own was no better than the rules, and Opus was. A person must still check "not enough evidence" cases, because Opus will name a cause anyway.

### How the Claude runs were isolated

Each subagent got a random token and one shell command that talks to a local server holding the case. It got no case id, file path or
answer. It did run inside Claude Code, so its context also held a general system prompt, the owner's general Claude instructions, and the
repository path, branch, changed file names and commit titles. None of these name a case or an answer. Afterwards
a script read each transcript and checked that it used only that command. All 508 finished sessions on the
holdout, harder and pre-registered sets passed, so none were discarded or rerun. Two sessions stopped without submitting and count as wrong
(holdout-035 with the single prompt and fresh-044 with the agent, both Haiku). Four Opus sessions were cut off when the run was stopped, as described above.

## Limits of this evaluation

- **Not independent.** Claude helped write the faults, the rules, the prompts and both later sets, and Claude is also the model tested.
- **Simulated.** Every fault is planted. None of this has been tried on a real incident.
- Each case ran once, so the intervals cover the choice of cases, not run-to-run variation.
- The rules know the list of fault types, which makes them a stronger baseline here than on faults nobody listed. The prompt also
  names the types.
- Faults are cleaner than in production. Each starts at a week boundary and continues, and weeks 1 to 4 are always healthy.
- The claim check covers numbers and column names in evidence claims. It skips whole numbers up to 10, multiples such as "100x",
  the summary and the action rationale. It does not prove that the reasoning is right.
- The hostile-text test covers six wordings, and the text reached the agent in 6 cases. It is not a security audit.

## Run it

```bash
pip install -r requirements-dev.txt
pytest tests/                                             # offline, uses a scripted model
python -m src.agent.evaluate run dev --system rules       # no key needed
python -m src.agent.evaluate run dev --system agent       # needs GEMINI_API_KEY
python -m src.agent.evaluate summary holdout --tags agent_haiku single_haiku rules     # the table above, from saved runs
python -m src.agent.evaluate summary hard --tags agent_opus agent_haiku single_haiku rules
python -m src.agent.evaluate summary fresh --tags rules agent_opus agent_haiku single_opus
```

Every scored run, with each tool call and result, is in [evals/recorded](../evals/recorded).

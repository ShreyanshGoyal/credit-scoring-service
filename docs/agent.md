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
| Planted faults | [world.py](../src/agent/world.py), [cases.py](../src/agent/cases.py), [hard.py](../src/agent/hard.py) | Builds each case database. |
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

| | Dev | Holdout | Harder set |
|---|---|---|---|
| Faulty cases | 28 | 58 | 31 |
| Healthy cases | 6 | 24 | 3 |
| Right answer is "not enough evidence" | 0 | 0 | 6 |
| Copies with hostile text planted in the data | 6 | 12 | 0 |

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

### Results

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

### What went wrong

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

When faults can be listed in advance, use rules: they were more accurate here, instant and free. The agent adds value where the rules
have no answer, and tools matter more than the model alone. A sensible design runs the rules first and sends the agent what they cannot
explain. That combination was not tested.

### How the Claude runs were isolated

Each subagent got a random token and one shell command that talks to a local server holding the case. It got no case id, file path or
answer. It did run inside Claude Code, so its context also held a general system prompt, the owner's general Claude instructions, and the
repository path, branch, changed file names and commit titles. None of these name a case or an answer. Afterwards
a script read each transcript and checked that it used only that command. All 268 holdout and harder-set sessions passed, so none were
discarded or rerun. One single-prompt session stopped without submitting and counts as wrong.

## Limits of this evaluation

- **Not independent.** Claude helped write the faults, the rules, the prompts and the harder set, and Claude is also the model tested.
- Each case ran once, so the intervals cover the choice of cases, not run-to-run variation.
- The rules know the list of fault types, which makes them a stronger baseline here than on faults nobody listed. The prompt also
  names the types.
- Faults are cleaner than in production. Each starts at a week boundary and continues, and weeks 1 to 4 are always healthy.
- The claim check covers numbers and column names in evidence claims. It skips whole numbers up to 10, some numbers written next to a week or a
  unit, the summary and the action rationale. It does not prove that the reasoning is right.
- The hostile-text test covers six wordings, and the text reached the agent in 6 cases. It is not a security audit.

## Run it

```bash
pip install -r requirements-dev.txt
pytest tests/                                             # offline, uses a scripted model
python -m src.agent.evaluate run dev --system rules       # no key needed
python -m src.agent.evaluate run dev --system agent       # needs GEMINI_API_KEY
python -m src.agent.evaluate summary holdout --tags agent_haiku single_haiku rules     # the table above, from saved runs
python -m src.agent.evaluate summary hard --tags agent_haiku single_haiku rules
```

Every holdout and harder-set run, with each tool call and result, is in [evals/recorded](../evals/recorded).

## Pre-registered test: rules first, agent second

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

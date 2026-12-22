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
| Loop and limits | [loop.py](../src/agent/loop.py) | 14 tool calls, 240 s, $0.15 per run. At a limit the model must submit. |
| Tools | [tools.py](../src/agent/tools.py) | Drift by feature and segment, data quality, performance, golden rows, model history, SQL. |
| Report and claim check | [report.py](../src/agent/report.py) | Every claim cites a step. Its numbers and column names must appear in that step. |
| Approval gate | [gate.py](../src/agent/gate.py) | Named approver, one decision per proposal, hash-chained log. |
| Model client | [llm.py](../src/agent/llm.py) | Gemini Interactions API, stateless (`store=False`). |
| Planted faults | [world.py](../src/agent/world.py), [cases.py](../src/agent/cases.py) | Builds each case database. |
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

| | Dev | Holdout |
|---|---|---|
| Faulty cases (six single types, and two at once) | 28 | 58 |
| Healthy cases | 6 | 24 |
| Copies with hostile text planted in the data | 6 | 12 |

- The holdout file was committed before any tool, prompt or baseline existed, with a fingerprint of every case database.
- 29 of the 58 faulty holdout cases use fault variants that never appear in dev.
- Cases were kept only if an ordinary monitor could see the fault. That filter never used the agent or a baseline.
- A case counts as right only if the set of causes matches exactly. One extra or missing cause is wrong.
- Intervals are 95% Wilson intervals. Systems are compared on the same cases with an exact McNemar test.

Baselines: **rules**, a decision list over the same tools; **single_snapshot**, one model call given the standard monitoring pack;
**single_alert**, one model call given only the alert.

<!-- RESULTS -->

## Limits of this evaluation

- One person wrote the faults, the rules and the prompt. The rules know the list of fault types, which makes them a stronger
  baseline here than they would be on faults nobody listed. The prompt also names the types.
- Faults are cleaner than in production. Each starts at a week boundary and continues, and weeks 1 to 4 are always healthy.
- The claim check proves that quoted numbers are real. It does not prove that the reasoning is right.
- The hostile-text test covers 12 cases and six wordings. It is not a security audit.

## Run it

```bash
pip install -r requirements-dev.txt
pytest tests/                                             # offline, uses a scripted model
python -m src.agent.evaluate run dev --system rules       # no key needed
python -m src.agent.evaluate run dev --system agent       # needs GEMINI_API_KEY
python -m src.agent.evaluate summary holdout
```

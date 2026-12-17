# Silent Audit

Audits ML training runs for silent failures.
Paste 5 to 10 loss and accuracy numbers.
Get 6 deterministic checks in seconds.
Every threshold is shown.
Missing numbers are marked UNVERIFIED.
No numbers are invented.
No LLM in the hot path.

Live agent: https://agentverse.ai/agents/details/agent1qffgf2g2rdr22n4yl8cpgn5auhama5qsme9x4dt3p8jn72n6jfk4kvp2xz9/profile
ASI:One handle: @silent-audit-ml
Try it: send `label shuffle`

## The checks

| Check | What it catches | Threshold |
|---|---|---|
| C1 Initial loss | Loss wiring or label mapping wrong from step one | Initial loss within 0.20 of ln(10) |
| C2 Chance level | Model learned no input-label relation | Final loss below 0.90 x ln(10) |
| C3 Single-batch overfit | Data pipeline or gradients broken | Single-batch loss below 0.10 |
| C4a Train/validation divergence | Labels do not match inputs, or split is dirty | Gap below 0.30, or validation above 0.20 |
| C4b Shuffled-label probe | Validation contains training samples | Probe accuracy below 0.20 |
| C5 Dead neurons / gradients | Dead ReLUs, NaN or oversized gradients | Dead fraction below 0.40, grad norm below 1e3 |
| C6 Split overlap | Train and validation overlap | Overlap below 0.01 |

Scope: balanced 10-class classification, no label smoothing.
Other class counts are out of scope and reported as such.

## Example

Input:

```
init_loss=2.33 final_loss=1.62 train_acc=0.384 val_acc=0.075
```

C4a fails. Train accuracy is 0.384. Validation accuracy is 0.075.
The gap is 0.309. Validation sits below chance.
That pattern points at labels not matching inputs.

Demo scenarios: `healthy`, `label shuffle`, `dead relu`, `leaked split`, `large lr`.

## Run the tests

```
python3 test_engine.py
```

Offline. No network. No accounts. No keys.

## Files

- `audit_engine.py` — the deterministic engine. Pure Python, no dependencies.
- `agent_hosted.py` — the single file running on Agentverse Hosted. The platform pre-creates `agent`. Do not create `Agent()`. Do not call `agent.run()`.
- `test_engine.py` — offline tests for the engine.

## How it replies

Chat Protocol. Immediate acknowledgement first. Diagnosis second.
Measured engine time is under 1 ms offline.

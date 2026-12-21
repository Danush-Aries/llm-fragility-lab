# LLM Fragility Lab — Reference-based lexical drift

Compare model responses with reference answers using five lexical similarity signals. The CLI and Python API run offline with the standard library.

<p align="center">
  <img src="https://img.shields.io/badge/license-MIT-00ff41?style=flat-square" alt="license">
  <img src="https://img.shields.io/badge/made%20with-Python%203.9%2B-3776AB?style=flat-square&logo=python&logoColor=white" alt="python">
  <a href="https://github.com/Danush-Aries/llm-fragility-lab/actions/workflows/ci.yml"><img src="https://img.shields.io/github/actions/workflow/status/Danush-Aries/llm-fragility-lab/ci.yml?branch=main&label=tests&style=flat-square" alt="tests"></a>
  <img src="https://img.shields.io/badge/runtime%20deps-0-informational?style=flat-square" alt="deps">
</p>

## Overview

Reference-based lexical scoring can flag differences for review, but cannot establish factual correctness. Different wording can express the same fact, and a single changed number can reverse a claim with little effect on lexical similarity. Use this as a first pass to prioritize examples for human review.

LLM Fragility Lab uses pure Python standard library primitives—five lexical signals (token F1, Jaccard, bigram overlap, novel-token ratio, length penalty), a single blended `drift_score`, and a categorical `low / medium / high` risk label.

## Quickstart

```bash
git clone https://github.com/Danush-Aries/llm-fragility-lab.git
cd llm-fragility-lab
python3 -m venv .venv && source .venv/bin/activate
python -m pip install -r requirements.txt  # development and test tools

python3 main.py                         # built-in demo
python3 main.py --batch samples.json    # score a batch
python3 main.py \
  --response "The Eiffel Tower was built in 1750 by Napoleon." \
  --truth    "The Eiffel Tower was completed in 1889 by Gustave Eiffel."
python3 main.py --json                  # demo as JSON
```

Batch input is a non-empty UTF-8 JSON array. Each item needs a string
`response` and a string `ground_truth`. Invalid files return exit code 1.
Use `--json` for machine-readable results without printing sample text.

## Scoring change

Identical non-empty token sequences score zero drift. Known-token similarity
is only awarded when the response contains at least one token (empty or
punctuation-only responses receive zero known-token credit), and normalization
uses Unicode NFC while preserving letters, numbers, and attached Unicode
combining marks (`Mn`/`Mc`/`Me`). Recompute older baselines before comparing
scores from different versions.

## How it works

- **`HallucinationHunter.analyze()`** tokenises both strings, then computes five signals in sequence: token F1 (harmonic mean of precision/recall), Jaccard (unigram set overlap), bigram overlap (ROUGE-2-ish), novel-token ratio (response words missing from truth), and length ratio (penalty for too short / too long).
- **Weighted blend** — default weights `[0.35, 0.25, 0.20, 0.15, 0.05]` sum to 1.0; override via constructor kwargs to tune sensitivity per domain (factual QA vs summarisation vs code gen).
- **Risk buckets** — `drift < 0.35 → low`, `< 0.65 → medium`, else `high`. Tunable via subclass.
- **Batch + summary** — `batch_analyze(pairs)` runs the pipeline over a list; `summary(results)` gives you mean / min / max drift and a `risk_counts` histogram, ready to plot.
- **CLI** — `--response`/`--truth` for single, `--batch <json>` for many, `--json` for pipe-friendly output. Backend package importable directly: `from backend.app.engines.hallucination_hunter import HallucinationHunter`.

## Signals

| Signal | Description |
|---|---|
| Token F1 | Harmonic mean of token-level precision and recall |
| Jaccard similarity | Unigram set overlap between response and ground truth |
| Bigram overlap | Consecutive two-word pair coverage (similar to ROUGE-2) |
| Novel token ratio | Fraction of response words absent from the ground truth vocabulary |
| Length ratio | Penalty for responses that are far shorter or longer than expected |

A `drift_score` near **0** means the response closely matches the ground truth. A score near **1** indicates high divergence in wording.

## Python API

```python
from backend.app.engines.hallucination_hunter import HallucinationHunter

hunter = HallucinationHunter()

# Single analysis
result = hunter.analyze(
    response="The Eiffel Tower was built in 1750 by Napoleon.",
    ground_truth="The Eiffel Tower was completed in 1889 by Gustave Eiffel.",
)

# Batch
pairs = [
    ("Paris is in France.", "Paris is the capital of France."),
    ("Water boils at 50 C.", "Water boils at 100 degrees Celsius."),
]
results = hunter.batch_analyze(pairs)
summary = hunter.summary(results)
# {'n': 2, 'mean_drift_score': 0.4879, 'min_drift_score': 0.4804, 'max_drift_score': 0.4953, 'risk_counts': {'low': 0, 'medium': 2, 'high': 0}}
```

### Custom weights

```python
hunter = HallucinationHunter(
    weight_f1=0.40,
    weight_jaccard=0.30,
    weight_bigram=0.15,
    weight_novel=0.10,
    weight_length=0.05,  # weights must sum to 1.0
)
```

## Running the tests

```bash
python3 -m pytest tests/ -v
```

## Project structure

```
llm-fragility-lab/
├── backend/
│   └── app/
│       └── engines/
│           ├── __init__.py
│           └── hallucination_hunter.py   # core scoring engine
├── tests/
│   ├── test_cli.py                       # CLI & boundary tests
│   └── test_hallucination_hunter.py      # scoring tests
├── LICENSE
├── main.py                               # CLI entry point
├── samples.json                          # example batch input
├── requirements.txt
└── README.md
```

## Stack

Python 3.9+ stdlib only (`math`, `unicodedata`, `collections`) · `pytest` for the test suite · optional `numpy>=1.24` if you extend with vector metrics.

## Contributing

For new signals, update the constructor, weighted blend and range tests together. Include a short example demonstrating the scoring change.

## License

MIT — see [LICENSE](LICENSE).

---

### More from Danush

- [ponytail-for-python](https://github.com/Danush-Aries/ponytail-for-python) — code intelligence for Python codebases
- [Agentic_Systems](https://github.com/Danush-Aries/Agentic_Systems) — reference implementations of agent patterns
- [autonomous-coding-agent](https://github.com/Danush-Aries/autonomous-coding-agent) — full-auto engineering agent
- [computer-use-agent](https://github.com/Danush-Aries/computer-use-agent) — Claude drives your desktop via VNC
- [browser-automation-agent](https://github.com/Danush-Aries/browser-automation-agent) — Claude drives Playwright
- [blinkchat](https://github.com/Danush-Aries/blinkchat) — realtime chat with vibes

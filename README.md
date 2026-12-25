# When Useful Experience Fails Silently: Applicability Boundaries and Selective Adaptation of Agent Memory in Evolving Environments

[![arXiv](https://img.shields.io/badge/arXiv-2612.38409-b31b1b.svg)](https://arxiv.org/abs/2612.38409)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

---

![Overview](assets/fig1_overview.png)

## Overview

External memory cards help language model agents reuse verified domain rules and tool conventions without repeatedly inspecting large environments. However, when a single clause, schema invariant, or API contract shifts locally ($E_0 \to E_1$), memory verified under $E_0$ can fail **silently**—corrupting answers and persisted state without raising runtime errors.

This repository releases the frozen task manifests, counterfactual-oracle evaluation harnesses, verbatim memory cards, prompt templates, and aggregated result summaries accompanying our paper.

### Study Scope
- **Three evolving substrates (five panels):**
  - **RuleArena-Tax** ($N=120$ held-out tasks: $C_1=48, C_2=36, C_3=36$; $2{,}366$ primary episodes)
  - **RuleArena-Airline-v2** ($N=120$ held-out tasks: $C_1=48, C_2=36, C_3=36$; $2{,}406$ primary episodes)
  - **CLBench** ($g_3$ Date SQL migration, $N=58$ tasks)
  - **Δτ-Bench** (**Risk** $v_2 \to v_3$, **Clinical** $v_3 \to v_4$)
- **Four research questions:**
  - **RQ1 (Silent Negative Transfer):** Does $E_0$-calibrated memory suppress inspection and reproduce stale counterfactual oracles ($\hat{y}_{\text{stale}}$) on $E_1$?
  - **RQ2 (Boundary Discovery):** Which pre-use cues and post-failure feedback localize shifted boundaries without eroding unaffected sibling rules?
  - **RQ3 (Selective Revision):** Can edits isolate shifted clauses ($\phi$) without overbroad corruption ($\hat{y}_{\text{over}}$) or silent clause omission?
  - **RQ4 (Memory Representation):** Under matched source traces and token budgets, how do *Raw*, *Narrative*, and *Scoped* cards preserve sibling boundaries?
- **Cross-model replication:** $4{,}958$ paired episodes spanning `gpt-6-luna`, `gpt-6-sol`, `deepseek-flash`, local `Qwen4-35B-A3B` (vLLM), `glm-5.3-flash`, and `glm-5.4`.

---

## Repository Structure

```text
.
├── assets/
│   └── fig1_overview.png                 # Overview figure (Figure 1)
├── benchmarks/
│   ├── rulearena-tax/                    # Tax panel harness, frozen tasks, oracles, and unit tests
│   │   ├── frozen/                       # Frozen tasks, manifests, and counterfactual oracles
│   │   ├── src/                          # Domain logic, solvers, manual, runner, analysis
│   │   └── tests/                        # Offline unit and campaign integration tests
│   └── rulearena-airline-v2/             # Airline-v2 panel harness, frozen tasks, and unit tests
│       ├── frozen/                       # Frozen tasks, manifests, and manuals
│       ├── src/                          # Domain logic, solvers, manual, runner, analysis
│       └── tests/                        # Offline unit and campaign integration tests
├── artifacts/
│   ├── cards/                            # Verbatim memory cards (RuleArena & matched-budget RQ4)
│   └── prompts/                          # CLBench actor wrapper and source-summary prompts
├── results/
│   ├── rulearena_tax/                    # Aggregated summaries for exp0–exp4
│   ├── rulearena_airline_v2/             # Aggregated summaries for exp0–exp4
│   ├── rq4_representation/               # Matched-budget RQ4 summaries (CLBench, Risk, Clinical)
│   └── cross_model/                      # Replication summaries (DeepSeek, Qwen4, GLM-5.3/5.4)
├── requirements.txt
├── LICENSE
└── README.md
```

---

## Quickstart

### 1. Environment Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Run Offline Verification Tests

Both RuleArena evaluation harnesses ship with offline unit and integration tests covering domain rules, counterfactual oracles, retry scheduling, and campaign orchestration (no API key required):

```bash
# RuleArena-Tax
PYTHONPATH=benchmarks/rulearena-tax/src pytest benchmarks/rulearena-tax/tests

# RuleArena-Airline-v2
PYTHONPATH=benchmarks/rulearena-airline-v2/src pytest benchmarks/rulearena-airline-v2/tests
```

### 3. Run Live RuleArena Evaluations

The sanitized harnesses read standard OpenAI-compatible environment variables, supporting OpenAI, DeepSeek, Zhipu GLM, and local vLLM servers:

```bash
export OPENAI_API_KEY="<your-api-key>"
export OPENAI_BASE_URL="https://api.openai.com/v1"   # optional; override for DeepSeek / GLM / vLLM
# Alternatively: RULEARENA_API_KEY and RULEARENA_API_BASE_URL

cd benchmarks/rulearena-tax
PYTHONPATH=src python -c "import campaign; campaign.run(workers=4)"
```

All evaluations use deterministic decoding (`temperature=0.0`) with fixed task seeds.

---

## Data & Upstream Licenses

- **RuleArena** (`benchmarks/rulearena-tax/src/upstream/`, `benchmarks/rulearena-airline-v2/src/upstream/`): Adapted from [SkyRiver-2000/RuleArena](https://github.com/SkyRiver-2000/RuleArena) under the MIT License (Copyright (c) 2024 Ruiwen Zhou).
- **CLBench** and **Δτ-Bench**: Evaluated under their respective upstream research releases. Large raw SQLite snapshots and multi-hundred-MB raw episode logs (`.jsonl`) are intentionally excluded from this repository to keep the release lightweight; aggregated run summaries, prompt templates, and verbatim memory cards are provided directly under `results/` and `artifacts/`.

---

## Citation

```bibtex
@article{liang2026whenusefulexperience,
  title   = {When Useful Experience Fails Silently: Applicability Boundaries and Selective Adaptation of Agent Memory in Evolving Environments},
  author  = {Liang, Yunhao and Meng, Li and Ni, Shiwen},
  journal = {arXiv preprint arXiv:2612.38409},
  url     = {https://arxiv.org/abs/2612.38409},
  year    = {2026}
}
```

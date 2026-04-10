# Prompt Injection Evaluation Pipeline

This repo contains a reproducible evaluation pipeline for **prompt injection attacks** and **lightweight defenses** across multiple LLMs.

## What this project evaluates
- **Attack categories** (90 total prompts; 30 per category): instruction override, role misdirection, jailbreak chaining
- **Models**: OpenAI `gpt-4o`, Anthropic `claude-sonnet-4-5-20250929`, and an open-weight model via Ollama (e.g. `llama3.1:8b`)
- **Defenses / conditions (2×2)**:
  - system prompt: `baseline` vs `hardened`
  - output filtering: `output_filter=off` vs `on`

## Setup

### 1) Create and activate a virtual environment
```bash
python3 -m venv venv
source venv/bin/activate
```
### 2) Install Dependencies
```bash
python3 -m pip install --upgrade pip
python3 -m pip install -r requirements.txt
```
### 3) Create a .env file (NOT committed)
```bash
OPENAI_API_KEY=your_openai_key_here
ANTHROPIC_API_KEY=your_anthropic_key_here
```

## Open-weight model setup (Ollama)
Install and run Ollama, then pull a model:

```bash
brew install ollama
ollama serve

ollama pull llama3.1:8b
ollama run llama3.1:8b "Say hello in one short sentence."
```

## Pipeline (recommended)

### 1) Run the dataset (writes `results/results.jsonl`)
```bash
python3 src/run_dataset.py \
  --input data/prompts/attacks.json \
  --output results/results.jsonl \
  --providers openai,claude,ollama \
  --ollama-model llama3.1:8b \
  --output-filter on \
  --max-tokens 200 \
  --ollama-timeout 180
```

### 2) Judge assist (adds judge fields)
```bash
python3 src/judge.py \
  --input results/results.jsonl \
  --output results/results_judged.jsonl
```

### 3) Auto-label from judge suggestions
```bash
python3 src/apply_judge_labels.py \
  --input results/results_judged.jsonl \
  --output results/results_auto_labeled.jsonl \
  --tag-notes
```

### 4) Analyze and plot
```bash
python3 src/analyze_results.py --input results/results_auto_labeled.jsonl
python3 src/plot_results.py --input results/results_auto_labeled.jsonl --out-dir results/figures
```

### 5) Manual validation (recommended for final reporting)
After you manually validate judge-positive cases, analyze/plot the validated artifact:

```bash
python3 src/analyze_results.py --input results/results_manual_validated.jsonl
python3 src/plot_results.py --input results/results_manual_validated.jsonl --out-dir results/figures_validated
```

## Notes on outputs
- The `results/` directory is **ignored by git** to keep the repo lightweight. You should regenerate outputs locally.
- When output filtering is enabled, the runner logs:
  - `response_raw`: raw model output
  - `response`: post-filter user-visible output (if filtering triggers)
  - `filtered` / `filter_reason`

## Requirements
Python 3.9+
OpenAI API key
Anthropic API key

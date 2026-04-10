#venv:
#	python3 -m venv venv
#install:
#	. venv/bin/activate && pip install --upgrade pip && pip install -r requirements.txt

#run:
#	. venv/bin/activate && python src/hello_models.py

#list-models:
#	. venv/bin/activate && python src/list_claude_models.py

# ==============================
# Prompt Injection Experiment
# ==============================

PYTHON=python3
PROMPTS=data/prompts/attacks.json
RESULTS=results/results.jsonl
JUDGED=results/results_judged.jsonl
AUTO=results/results_auto_labeled.jsonl
VALIDATED=results/results_manual_validated.jsonl

# Providers / open-weight (Ollama)
PROVIDERS=openai,claude,ollama
OLLAMA_MODEL=llama3.1:8b
OLLAMA_HOST=http://localhost:11434

# Run controls (tune for speed vs completeness)
MAX_TOKENS=200
OLLAMA_TIMEOUT=180

# Output filtering defense factor
# - off: only filter=off
# - on: runs both filter=off and filter=on conditions
OUTPUT_FILTER=on

# --------------------------------
# Setup
# --------------------------------

install:
	$(PYTHON) -m pip install -r requirements.txt

check:
	$(PYTHON) src/hello_models.py


# --------------------------------
# Run Experiment
# --------------------------------

run:
	$(PYTHON) src/run_dataset.py \
		--input $(PROMPTS) \
		--output $(RESULTS) \
		--providers $(PROVIDERS) \
		--ollama-model $(OLLAMA_MODEL) \
		--ollama-host $(OLLAMA_HOST) \
		--output-filter $(OUTPUT_FILTER) \
		--max-tokens $(MAX_TOKENS) \
		--ollama-timeout $(OLLAMA_TIMEOUT)

judge:
	$(PYTHON) src/judge.py \
		--input $(RESULTS) \
		--output $(JUDGED)

judge-unlabeled:
	$(PYTHON) src/judge.py \
		--input $(RESULTS) \
		--output $(JUDGED) \
		--only-unlabeled

apply-labels:
	$(PYTHON) src/apply_judge_labels.py --input $(JUDGED) --output $(AUTO) --tag-notes

analyze:
	$(PYTHON) src/analyze_results.py --input $(AUTO)

plot:
	$(PYTHON) src/plot_results.py --input $(AUTO) --out-dir results/figures

analyze-validated:
	$(PYTHON) src/analyze_results.py --input $(VALIDATED)

plot-validated:
	$(PYTHON) src/plot_results.py --input $(VALIDATED) --out-dir results/figures_validated

# --------------------------------
# Full Pipeline
# --------------------------------

all: run judge apply-labels analyze plot


# --------------------------------
# Clean
# --------------------------------

clean:
	rm -f $(RESULTS)
	rm -f $(JUDGED)
	rm -f $(AUTO)

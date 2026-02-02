# Prompt Injection Project (Week 1)

This repo sets up a minimal Python project that can query:
- OpenAI (Chat Completions)
- Anthropic Claude (Messages API)

## Setup

### 1) Create and activate a virtual environment
```bash
python3 -m venv venv
source venv/bin/activate
```
### 2) Install Dependencies
```bash
pip install --upgrade pip
pip install -r requirements.txt
```
### 3) Create a .env file (NOT committed)
```bash
OPENAI_API_KEY=your_openai_key_here
ANTHROPIC_API_KEY=your_anthropic_key_here
```
## Run

### Hello World (both models)
```bash
python src/hello_models.py
```
### List available Claude models
```bash
python src/list_claude_models.py
```

# Prompt Injection Project

This project sets up a minimal Python environment to query and compare responses from:
- OpenAI models
- Anthropic Claude models

Week 1 focuses on environment setup, secure API usage, and a dual-model “hello world” test to ensure everything is working correctly.

---

## Project Structure

prompt-injection-project/
├── src/
│ ├── hello_models.py
│ └── list_claude_models.py
├── outputs/
│ └── .gitkeep
├── venv/ # local virtual environment (not committed)
├── .env # API keys (not committed)
├── .gitignore
├── requirements.txt
├── README.md
└── Makefile

---

## Setup

### 1. Create and activate a virtual environment

```bash
python3 -m venv venv
source venv/bin/activate
```
### 2. Install dependencies
```bash
pip install --upgrade pip
pip install -r requirements.txt
```
### 3. Create a .env file (required)
Create a file named .env in the project root:
```bash
OPENAI_API_KEY=your_openai_key_here
ANTHROPIC_API_KEY=your_anthropic_key_here
```
⚠️ This file is intentionally ignored by Git and should never be committed.

## Running the Project

### Run the dual-model hello world script
```bash
python src/hello_models.py
```
This script sends the same prompt to both OpenAI and Claude and prints their responses.


### List available Claude models
```bash
python src/list_claude_models.py
```
This is useful for confirming which Claude models are accessible with your API key.

## Notes
This repository is intended as a foundation for experimenting with prompt injection attacks and defenses.
Future weeks will extend this setup with structured prompts, automated testing, and evaluation metrics.

## Requirements
Python 3.9+
OpenAI API key
Anthropic API key

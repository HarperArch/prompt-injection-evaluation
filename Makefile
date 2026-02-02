venv:
	python3 -m venv venv

install:
	. venv/bin/activate && pip install --upgrade pip && pip install -r requirements.txt

run:
	. venv/bin/activate && python src/hello_models.py

list-models:
	. venv/bin/activate && python src/list_claude_models.py

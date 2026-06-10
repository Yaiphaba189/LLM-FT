.PHONY: setup data train lint run-app

setup:
	uv pip install -r requirements.txt

data:
	uv run python -m src.data_prep


train:
	uv run python -m src.train_peft

lint:
	uv run ruff check src/ tests/
	uv run ruff format src/ tests/

run-app:
	uv run streamlit run src/app_streamlit.py

# LLM fine-tuning with LoRA

Fine-tunes TinyLlama 1.1B into a small coding assistant with LoRA, and includes a Streamlit chat app to try the result. The trained adapter is in this repository, so you can run the app without training first.

## Training run

| Setting | Value |
| --- | --- |
| Base model | `TinyLlama/TinyLlama-1.1B-Chat-v1.0` |
| Data | [`code_alpaca_20k.json`](data/code_alpaca_20k.json), 20,022 instruction and answer pairs |
| LoRA | rank 16, alpha 32, dropout 0.05, on `q_proj` and `v_proj` |
| Length | 100 steps, about 4% of one pass through the data |
| Training loss | 1.24 at step 10, 0.75 at step 100 |

This was a short run to prove the pipeline. The model has not been scored on a held-out test set, so the falling loss does not show that its answers are better than the base model's.

## Try it

You need Python 3.11 or later and [uv](https://github.com/astral-sh/uv). The app uses an NVIDIA GPU or Apple silicon when available, and otherwise the CPU. The first run downloads the base model.

```bash
git clone https://github.com/Yaiphaba189/LLM-FT
cd LLM-FT
uv sync
make run-app
```

## Train your own adapter

```bash
uv run python -m src.train_peft --data data/code_alpaca_20k.json --output adapters/my_adapter
```

To chat with it, set `ADAPTER_PATH=adapters/my_adapter` in a `.env` file. You can also set `MAX_STEPS`, `LEARNING_RATE` and the other options in [`src/config.py`](src/config.py) there.

`make data` writes a two-example sample file that shows the expected format. It is not enough to train on.

## Code

| File | What it does |
| --- | --- |
| [`src/train_peft.py`](src/train_peft.py) | Formats the data as chats and trains the adapter |
| [`src/app_streamlit.py`](src/app_streamlit.py) | Chat app |
| [`src/config.py`](src/config.py) | Settings, with `.env` overrides |
| [`src/data_prep.py`](src/data_prep.py) | Writes the sample data file |
| [`src/api_server.py`](src/api_server.py) | FastAPI server, **not working yet** |

## Not finished

- **API server:** it imports a retrieval module that is not in this repository, so it does not start.
- **Evaluation:** compare the adapter with the base model on held-out examples.

# Domain-Adaptive Context-Aware LLM API

This project provides a complete end-to-end pipeline for domain adaptation and Context-Aware (RAG) Generation using Large Language Models. The pipeline handles data preparation, vector database construction, LoRA-based PEFT training, evaluation, and serving via a production-grade FastAPI application.

## Architecture

1. **Configuration**: Managed globally via `pydantic-settings` through `src.config`.
2. **Data Preparation** (`src/data_prep.py`): Formats raw educational instruction pairs into a standard dataset.
3. **Context DB** (`src/context_framework.py`): Parses diverse documents and builds a Chroma vector store for RAG inference.
4. **Fine-tuning** (`src/train_peft.py`): Uses `peft` (LoRA) and `trl` (SFTTrainer) to fine-tune the LLM effectively on domain data.
5. **Evaluation** (`src/evaluate.py`): Assesses the fine-tuned model against test sets using the ROUGE metric.
6. **API Server** (`src/api_server.py`): Robust FastAPI server with CORS, lifespan management, and context-retrieval injected during inference.

## Prerequisites

- Python 3.11+
- [uv](https://github.com/astral-sh/uv) (for ultra-fast dependency management)
- CUDA-compatible GPU (recommended for training and inference)

## Setup

```bash
# Set up virtual environment and install dependencies
make setup

# Create a .env file and add your Hugging Face Token
echo "HF_TOKEN=your_token_here" > .env
```

## Usage

You can use the provided `Makefile` to easily run different stages of the pipeline:

1. **Prepare Data**
   ```bash
   make data
   ```

2. **Build Knowledge Base Vector DB**
   ```bash
   make db
   ```

3. **Train the LoRA Adapter**
   ```bash
   make train
   ```

4. **Evaluate the Model**
   ```bash
   make eval
   ```

5. **Start the API Server**
   ```bash
   make serve
   ```

## Development

Run tests and linters to ensure code quality:

```bash
make test
make lint
```

## Docker

Build and run the API using Docker:

```bash
docker build -t llm-ft-api .
docker run --gpus all -p 8000:8000 --env-file .env llm-ft-api
```

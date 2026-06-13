# LLM-FT Setup Guide

This guide will walk you through setting up the Domain-Adaptive Context-Aware LLM API project on your local machine.

## Prerequisites

Before you begin, ensure you have the following installed:

1. **Python 3.11+**: Ensure Python is available on your system.
2. **uv**: We use `uv` for ultra-fast dependency management. You can install it using pip if you haven't already:
   ```bash
   pip install uv
   ```
3. **CUDA-compatible GPU** (Recommended): A GPU is highly recommended for training and running inferences efficiently.

## 1. Environment Setup

First, navigate to your project directory and use the provided `Makefile` to install all dependencies. 

```bash
make setup
```
This command runs `uv pip install -r requirements.txt`, setting up the virtual environment with all required packages.

## 2. Configuration

You need to configure the environment variables for the application.

1. Copy the `example env` file to `.env`:
   ```bash
   cp "example env" .env
   ```
2. Open the `.env` file and review the settings. The default template looks like this:
   ```env
   # .env template for production
   HF_XET_HIGH_PERFORMANCE=1

   # Server configuration
   PORT=8000
   HOST=0.0.0.0
   LOG_LEVEL=info

   # Model configuration
   MODEL_NAME=TinyLlama/TinyLlama-1.1B-Chat-v1.0
   ADAPTER_PATH=adapters/domain_adapter
   DB_PATH=chroma_db/
   ```
3. **Hugging Face Token**: If you are using gated models from Hugging Face, you will also need to add your token to the `.env` file:
   ```env
   HF_TOKEN=your_token_here
   ```

## 3. Running the Pipeline

You can run the various stages of the project using the commands provided in the `Makefile`.

### Prepare Data
To format raw educational instruction pairs into a standard dataset, run:
```bash
make data
```

### Train the Model
To train the LoRA Adapter on the prepared data, run:
```bash
make train
```

### Run the Application
To start the Streamlit application interface, run:
```bash
make run-app
```

## Development and Code Quality

If you are contributing to the codebase or making changes, ensure your code passes formatting and linting checks:

```bash
make lint
```
This will run `ruff` to check and format the `src/` and `tests/` directories.

import os
import logging
import torch
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from contextlib import asynccontextmanager
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
from src.context_framework import retrieve_context
from src.config import settings

# Configure logging
logging.basicConfig(
    level=settings.log_level.upper(), format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)

# Global model variables
model = None
tokenizer = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global model, tokenizer

    logger.info(f"Loading base model: {settings.model_name}")
    try:
        tokenizer = AutoTokenizer.from_pretrained(settings.model_name)
        # For production, load in 16-bit or 8-bit depending on hardware
        base_model = AutoModelForCausalLM.from_pretrained(
            settings.model_name, device_map="auto", torch_dtype=torch.float16
        )

        logger.info(f"Loading LoRA adapters from {settings.adapter_path}")
        if os.path.exists(settings.adapter_path):
            model = PeftModel.from_pretrained(base_model, settings.adapter_path)
            logger.info("Model and adapters loaded successfully.")
        else:
            logger.warning("Adapter path not found. Running with base model only.")
            model = base_model

    except Exception as e:
        logger.error(f"Failed to load model during startup: {e}")
        model, tokenizer = None, None

    yield
    # Cleanup on shutdown
    logger.info("Shutting down model and freeing memory.")
    model = None
    torch.cuda.empty_cache()


app = FastAPI(
    title="Domain-Adaptive Context-Aware LLM API",
    description="Production API for RAG-augmented PEFT Inference",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class QueryRequest(BaseModel):
    query: str = Field(..., description="The user's query")
    max_tokens: int = Field(100, description="Maximum new tokens to generate")


class QueryResponse(BaseModel):
    query: str
    context_used: str
    response: str


@app.post("/generate", response_model=QueryResponse)
async def generate_response(request: QueryRequest):
    if not model or not tokenizer:
        raise HTTPException(status_code=503, detail="Model is not loaded or currently unavailable.")

    try:
        logger.info(f"Retrieving context for query: {request.query}")
        context = retrieve_context(request.query, db_path=settings.db_path)

        prompt = f"Context: {context}\nQuestion: {request.query}\nAnswer:"

        logger.info("Generating response from LLM...")
        inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

        # Disable gradient calculation for inference
        with torch.no_grad():
            outputs = model.generate(**inputs, max_new_tokens=request.max_tokens)

        # Decode only the newly generated tokens
        response_text = tokenizer.decode(
            outputs[0][inputs["input_ids"].shape[1] :], skip_special_tokens=True
        )

        logger.info("Response generated successfully.")
        return QueryResponse(
            query=request.query,
            context_used=context if context else "No relevant context found.",
            response=response_text.strip(),
        )
    except Exception as e:
        logger.exception(f"Error generating response: {e}")
        raise HTTPException(status_code=500, detail="Internal server error during generation.")


@app.get("/health")
async def health_check():
    status = "healthy" if model is not None else "degraded"
    return {"status": status, "model": settings.model_name, "adapter": settings.adapter_path}

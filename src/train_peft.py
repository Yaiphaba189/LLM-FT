import os
import argparse
import logging
from transformers import AutoModelForCausalLM, AutoTokenizer, TrainingArguments
from peft import LoraConfig, get_peft_model
from datasets import load_dataset
from trl import SFTTrainer

from src.config import settings

logger = logging.getLogger(__name__)


def train_peft_model(model_name: str = None, output_dir: str = None, data_path: str = None):
    """
    Phase 4: PEFT-Based Domain Adaptation
    Implements LoRA Fine-Tuning.
    """
    model_name = model_name or settings.model_name
    output_dir = output_dir or settings.adapter_path
    data_path = data_path or settings.train_data_path

    logger.info(f"Loading base model '{model_name}' for PEFT...")
    try:
        tokenizer = AutoTokenizer.from_pretrained(model_name)
    except Exception as e:
        logger.error(f"Error loading tokenizer: {e}")
        return

    tokenizer.pad_token = tokenizer.eos_token

    # In production, we'd probably use BitsAndBytesConfig for quantization here.
    model = AutoModelForCausalLM.from_pretrained(model_name, device_map="auto")

    logger.info("Applying LoRA adapters...")
    lora_config = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
    )

    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    logger.info(f"Preparing dataset from {data_path}...")
    if not os.path.exists(data_path):
        logger.error(f"Dataset not found at {data_path}. Run data_prep.py first.")
        return

    dataset = load_dataset("json", data_files={"train": data_path})["train"]

    def formatting_prompts_func(example):
        # We need to map the instruction/response pairs into proper chat format
        if isinstance(example.get("instruction"), list):
            output_texts = []
            for i in range(len(example["instruction"])):
                context_val = example.get("context", example.get("input", [""] * len(example["instruction"])))[i]
                response_val = example.get("response", example.get("output", [""] * len(example["instruction"])))[i]
                instruction_val = example["instruction"][i]
                
                messages = []
                if context_val:
                    messages.append({"role": "system", "content": f"You are a coding assistant. Use the following context to help answer the user:\n\n{context_val}"})
                else:
                    messages.append({"role": "system", "content": "You are a helpful coding assistant."})
                    
                messages.append({"role": "user", "content": instruction_val})
                messages.append({"role": "assistant", "content": response_val})
                
                text = tokenizer.apply_chat_template(messages, tokenize=False)
                output_texts.append(text)
            return output_texts
        else:
            context_val = example.get("context", example.get("input", ""))
            response_val = example.get("response", example.get("output", ""))
            instruction_val = example.get("instruction", "")
            
            messages = []
            if context_val:
                messages.append({"role": "system", "content": f"You are a coding assistant. Use the following context to help answer the user:\n\n{context_val}"})
            else:
                messages.append({"role": "system", "content": "You are a helpful coding assistant."})
                
            messages.append({"role": "user", "content": instruction_val})
            messages.append({"role": "assistant", "content": response_val})
            
            return tokenizer.apply_chat_template(messages, tokenize=False)

    logger.info("Configuring SFTTrainer...")
    training_args = TrainingArguments(
        output_dir=output_dir,
        per_device_train_batch_size=settings.per_device_train_batch_size,
        gradient_accumulation_steps=settings.gradient_accumulation_steps,
        learning_rate=settings.learning_rate,
        logging_steps=10,
        max_steps=settings.max_steps,
        optim="adamw_torch",
        save_strategy="steps",
        save_steps=50,
    )

    trainer = SFTTrainer(
        model=model,
        train_dataset=dataset,
        args=training_args,
        formatting_func=formatting_prompts_func,
    )

    logger.info("Fine-tuning using domain dataset...")
    trainer.train()

    logger.info(f"Saving adapter weights to {output_dir}...")
    trainer.model.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)
    logger.info("Training complete.")


if __name__ == "__main__":
    logging.basicConfig(level=settings.log_level.upper())
    parser = argparse.ArgumentParser(description="Train LoRA adapter on domain dataset")
    parser.add_argument("--model", type=str, default=settings.model_name, help="Base model name")
    parser.add_argument(
        "--output", type=str, default=settings.adapter_path, help="Path to save adapters"
    )
    parser.add_argument(
        "--data", type=str, default=settings.train_data_path, help="Path to training data"
    )
    args = parser.parse_args()

    train_peft_model(model_name=args.model, output_dir=args.output, data_path=args.data)

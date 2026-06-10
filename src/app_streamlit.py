import streamlit as st
import torch
import logging
import sys
import os

# Add project root to sys.path so 'src' can be imported
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

from src.config import settings

# Configure logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

# --- Page Configuration & Styling ---
st.set_page_config(
    page_title="Domain-Adaptive LLM",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    /* Premium aesthetics */
    .stApp {
        background-color: #0E1117;
        font-family: 'Inter', sans-serif;
    }
    .main-title {
        text-align: center;
        background: -webkit-linear-gradient(45deg, #FF6B6B, #4ECDC4);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-size: 3em;
        font-weight: 800;
        margin-bottom: 0;
    }
    .sub-title {
        text-align: center;
        color: #A0AEC0;
        font-size: 1.2em;
        margin-bottom: 2em;
    }
    .context-box {
        background: rgba(255, 255, 255, 0.05);
        border-radius: 10px;
        padding: 15px;
        border: 1px solid rgba(255, 255, 255, 0.1);
        backdrop-filter: blur(10px);
        margin-bottom: 15px;
    }
    .context-title {
        color: #4ECDC4;
        font-weight: 600;
        margin-bottom: 10px;
    }
    .comparison-col {
        background: rgba(0, 0, 0, 0.2);
        border-radius: 10px;
        padding: 20px;
        border: 1px solid rgba(255, 255, 255, 0.05);
    }
    .stChatMessage {
        border-radius: 10px;
        border: 1px solid rgba(255, 255, 255, 0.05);
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# --- Resource Loading (Cached) ---
@st.cache_resource(show_spinner="Loading models into memory (this may take a minute)...")
def load_models():
    """Load tokenizer, base model, and LoRA model."""
    logger.info(f"Loading Base Model: {settings.model_name}")
    try:
        tokenizer = AutoTokenizer.from_pretrained(settings.model_name)
        # Force MPS or CPU if CUDA is unavailable
        device = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"
        
        # Load base model. Use float16 for efficiency if MPS/CUDA.
        dtype = torch.float16 if device in ["cuda", "mps"] else torch.float32
        base_model = AutoModelForCausalLM.from_pretrained(
            settings.model_name,
            device_map=device,
            torch_dtype=dtype,
        )
        
        logger.info(f"Loading LoRA Model from {settings.adapter_path}")
        try:
            lora_model = PeftModel.from_pretrained(base_model, settings.adapter_path)
            lora_model.eval()
            return tokenizer, lora_model, device
        except Exception as e:
            logger.warning(f"Failed to load LoRA adapter. Using Base model only. Error: {e}")
            base_model.eval()
            return tokenizer, base_model, device

    except Exception as e:
        logger.error(f"Error loading models: {e}")
        st.error(f"Failed to load models: {e}")
        return None, None, None

tokenizer, model, device = load_models()

# --- Utility Functions ---
def generate_response(model, tokenizer, prompt, max_tokens, temperature, top_p):
    if model is None or tokenizer is None:
        return "Model not loaded."
        
    inputs = tokenizer(prompt, return_tensors="pt").to(device)
    
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            do_sample=temperature > 0,
            pad_token_id=tokenizer.eos_token_id
        )
        
    # Decode only new tokens
    generated_text = tokenizer.decode(outputs[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
    
    # Truncate hallucinated repetitions of the prompt template
    stop_strings = ["Instruction:", "Context:", "Response:"]
    for stop_str in stop_strings:
        if stop_str in generated_text:
            generated_text = generated_text.split(stop_str)[0]
            
    return generated_text.strip()


import json
import os

# --- UI Layout ---
st.markdown("<div class='main-title'>LoRA Fine-Tuning Evaluation</div>", unsafe_allow_html=True)
st.markdown("<div class='sub-title'>Evaluate your Domain-Adaptive Model Performance</div>", unsafe_allow_html=True)

# Sidebar Configuration
with st.sidebar:
    st.header("🔬 Evaluation Setup")
    
    st.subheader("Model Configuration")
    st.caption("Active Model: **Fine-Tuned (LoRA)**")
    
    st.subheader("Generation Parameters")
    max_tokens = st.slider("Max New Tokens", min_value=10, max_value=500, value=250, step=10)
    temperature = st.slider("Temperature", min_value=0.0, max_value=2.0, value=0.7, step=0.1)
    top_p = st.slider("Top-P", min_value=0.1, max_value=1.0, value=0.9, step=0.05)
    

    st.markdown("---")
    
    if os.path.exists(os.path.join(settings.adapter_path, "adapter_config.json")):
        with st.expander("LoRA Adapter Info"):
            try:
                with open(os.path.join(settings.adapter_path, "adapter_config.json"), "r") as f:
                    adapter_conf = json.load(f)
                    st.json(adapter_conf)
            except Exception:
                st.caption("Unable to load adapter configuration.")
    st.caption(f"Device: `{device.upper() if device else 'Unknown'}`")

# Main Content Area
if "messages" not in st.session_state:
    st.session_state.messages = []

# Display chat history
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# Chat Input
if prompt := st.chat_input("Ask a question (e.g., 'What is LLM?'):"):
    # Append user message
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    # Handle basic greetings instantly
    simple_greetings = ["hi", "hello", "hey", "hi there", "hello there", "good morning", "good evening"]
    if prompt.strip().lower() in simple_greetings:
        with st.chat_message("assistant"):
            response = "Hello! I am your Domain-Adaptive Coding Assistant. How can I help you with your code today?"
            st.markdown(response)
            st.session_state.messages.append({"role": "assistant", "content": response, "context": ""})
            st.stop()

    # Use native chat template for perfect behavior
    chat_messages = []
    chat_messages.append({"role": "system", "content": "You are a helpful coding assistant."})
    chat_messages.append({"role": "user", "content": prompt})
    
    # Format the prompt using the model's native template
    try:
        full_prompt = tokenizer.apply_chat_template(chat_messages, tokenize=False, add_generation_prompt=True)
    except Exception:
        # Fallback if chat template isn't available
        full_prompt = f"Instruction: {prompt}\nResponse:"

    # Generation Mode
    with st.chat_message("assistant"):
        with st.spinner("Generating response..."):
            
            response = generate_response(model, tokenizer, full_prompt, max_tokens, temperature, top_p)
            
            st.markdown(response)
            st.session_state.messages.append({"role": "assistant", "content": response})

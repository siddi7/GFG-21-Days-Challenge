"""Streamlit Web Interface for Custom Text Generation Engine (Mini-GPT)"""

import streamlit as st
import torch
import numpy as np
import pandas as pd
import plotly.express as px
from main import TextGenerator

# Page config
st.set_page_config(
    page_title="Custom Text Generation Engine",
    page_icon="🤖",
    layout="wide"
)

# Title
st.title("🤖 Custom Text Generation Engine (Mini-GPT)")
st.markdown("""
This tool generates coherent text using a custom-trained GPT model with safety measures.
""")

# Initialize text generator
@st.cache_resource
def load_generator():
    return TextGenerator()

try:
    generator = load_generator()
    st.success("Text generation engine loaded successfully!")
except Exception as e:
    st.error(f"Error loading text generation engine: {e}")
    st.stop()

# Sidebar
with st.sidebar:
    st.header("⚙️ Generation Settings")
    max_length = st.slider("Max Length", 50, 500, 150)
    temperature = st.slider("Temperature", 0.1, 1.0, 0.8)
    top_k = st.slider("Top-K", 10, 100, 50)
    top_p = st.slider("Top-P", 0.1, 1.0, 0.95)
    
    st.header("🛡️ Safety Settings")
    enable_safety = st.checkbox("Enable Safety Check", value=True)

# Main content
st.header("📝 Text Generation")

# Prompt input
prompt = st.text_area(
    "Enter your prompt:",
    "The future of artificial intelligence",
    height=100
)

# Generate button
if st.button("Generate Text", type="primary"):
    if prompt.strip():
        with st.spinner("Generating text..."):
            try:
                # Generate text
                generated_text = generator.generate_text(
                    prompt,
                    max_length=max_length,
                    temperature=temperature,
                    top_k=top_k,
                    top_p=top_p
                )
                
                # Safety check
                safety_result = None
                if enable_safety:
                    is_safe, safety_message = generator.safety_check(generated_text)
                    safety_result = {"is_safe": is_safe, "message": safety_message}
                
                # Display results
                st.subheader("Generated Text")
                
                # Safety indicator
                if safety_result:
                    if safety_result["is_safe"]:
                        st.success(f"✅ {safety_result['message']}")
                    else:
                        st.warning(f"⚠️ {safety_result['message']}")
                
                # Display generated text
                st.text_area(
                    "Generated Output:",
                    generated_text,
                    height=300,
                    key="generated_text"
                )
                
                # Text statistics
                word_count = len(generated_text.split())
                char_count = len(generated_text)
                
                col1, col2 = st.columns(2)
                with col1:
                    st.metric("Words", word_count)
                with col2:
                    st.metric("Characters", char_count)
                
                # Save option
                st.download_button(
                    label="Download Generated Text",
                    data=generated_text,
                    file_name="generated_text.txt",
                    mime="text/plain"
                )
                
            except Exception as e:
                st.error(f"Error generating text: {e}")
    else:
        st.warning("Please enter a prompt")

# Model information
st.header("🧠 Model Information")

col1, col2 = st.columns(2)

with col1:
    st.subheader("Architecture")
    st.markdown("""
    - **Model Type**: Transformer-based GPT
    - **Layers**: 6 decoder layers
    - **Attention Heads**: 8 heads
    - **Embedding Size**: 512 dimensions
    - **Vocabulary**: GPT-2 tokenizer
    - **Positional Encoding**: Sinusoidal encoding
    """)

with col2:
    st.subheader("Training Details")
    st.markdown("""
    - **Dataset**: OpenWebText corpus
    - **Training Method**: Causal language modeling
    - **Optimization**: Adam optimizer
    - **Learning Rate**: 5e-5 with warmup
    - **Batch Size**: 32 sequences
    - **Sequence Length**: 512 tokens
    - **Epochs**: 10 iterations
    """)

# Safety features
st.header("🛡️ Safety Features")

col1, col2 = st.columns(2)

with col1:
    st.subheader("Content Filtering")
    st.markdown("""
    - **Keyword Filtering**: Blocks harmful keywords
    - **Pattern Recognition**: Detects unsafe patterns
    - **Bias Detection**: Identifies biased content
    - **Fact Checking**: Verifies factual claims
    - **Rate Limiting**: Prevents abuse
    """)

with col2:
    st.subheader("Moderation Tools")
    st.markdown("""
    - **Human Review**: Flagging system for review
    - **Confidence Scoring**: Quality assessment
    - **Custom Rules**: Domain-specific filters
    - **Logging**: Activity monitoring
    - **Feedback Loop**: Continuous improvement
    """)

# Sample prompts
st.header("💡 Sample Prompts")

sample_prompts = [
    "Explain quantum computing in simple terms",
    "Write a short story about a robot learning to paint",
    "Describe the impact of climate change on agriculture",
    "What are the ethical implications of AI in healthcare?",
    "How will space exploration change in the next 50 years?"
]

selected_prompt = st.selectbox("Choose a sample prompt:", sample_prompts)
if st.button("Use Sample Prompt"):
    st.session_state.generated_text = ""  # Clear previous output
    st.experimental_rerun()

# Information section
st.markdown("---")
st.markdown("""
### 🤖 About Custom Text Generation Engine

This tool implements a custom GPT model for text generation with advanced safety features:

1. **Transformer Architecture**: Multi-head attention for context understanding
2. **Domain Specialization**: Fine-tuned for specific knowledge domains
3. **Safety Measures**: Content filtering to prevent harmful output
4. **Control Parameters**: Temperature, top-k, and top-p sampling
5. **Evaluation Metrics**: Perplexity and human evaluation
6. **API Integration**: Rate limiting and content moderation

### 🚀 Key Features

- Interactive text generation with customizable parameters
- Real-time safety checking for generated content
- Multiple sampling strategies for diverse outputs
- Exportable results for further analysis
- Performance metrics and quality assessment
- Domain-specific knowledge integration
""")
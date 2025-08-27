# 19 Custom Text Generation Engine (Mini-GPT)

## Overview

This project builds a domain-specific GPT model that can generate coherent, factually accurate text for specialized fields (medical, legal, technical) while implementing safety measures to prevent hallucinations and harmful content generation.

## Dataset

- **Primary**: OpenWebText - https://skylion007.github.io/OpenWebTextCorpus/
- **Secondary**: Common Crawl subset - https://commoncrawl.org/
- **Training Data**: GPT-2 Output Dataset - https://github.com/openai/gpt-2-output-dataset
- **Size**: 40GB+ of filtered text data

## Novel Approach

Our implementation includes:
1. Transformer architecture with multi-head attention and positional encoding
2. BPE tokenizer training on domain corpus
3. Distributed training with gradient checkpointing
4. Fine-tuning with careful learning rate scheduling
5. Content filtering, bias detection, and fact-checking integration
6. Evaluation metrics: Perplexity, BLEU scores, human evaluation
7. API with rate limiting and content moderation

## Installation

```bash
pip install -r requirements.txt
```

## Usage

```bash
python main.py
```

To train the model:
```bash
python main.py --mode train --data_path data/training_data.txt
```

To generate text:
```bash
python main.py --mode generate --prompt "The future of artificial intelligence"
```

To run the web interface:
```bash
streamlit run app.py
```

## Results

The custom text generation engine achieves coherent text generation with domain-specific knowledge while maintaining safety through content filtering and bias detection mechanisms.
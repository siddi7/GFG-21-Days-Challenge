# 08 Custom Text Generation Engine (Mini-GPT)

## Overview

This project builds a custom text generation engine (Mini-GPT) that can generate coherent, factually accurate text for specialized fields while implementing safety measures to prevent hallucinations and harmful content generation.

## Dataset

- **Primary**: OpenWebText - https://skylion007.github.io/OpenWebTextCorpus/
- **Secondary**: Common Crawl subset - https://commoncrawl.org/
- **Training Data**: GPT-2 Output Dataset - https://github.com/openai/gpt-2-output-dataset
- **Size**: 40GB+ of filtered text data

## Novel Approach

Our implementation includes:
1. Transformer-based architecture with multi-head attention
2. Custom tokenizer training on domain corpus
3. Distributed training with gradient checkpointing
4. Fine-tuning with careful learning rate scheduling
5. Content filtering and bias detection
6. Fact-checking integration for accuracy
7. Safety measures for responsible AI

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
python main.py --mode train --dataset data/training_texts.txt
```

To generate text:
```bash
python main.py --mode generate --prompt "The future of artificial intelligence"
```

## Results

The Mini-GPT model achieves coherent text generation with safety measures and can be fine-tuned for domain-specific applications.
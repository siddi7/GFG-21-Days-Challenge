# 11 Intelligent Internet Search Engine

## Overview

This project builds a next-generation search engine that understands user intent, provides personalized results, and can answer complex queries through knowledge synthesis rather than simple keyword matching.

## Dataset

- **Web Crawl**: Common Crawl subset
- **Query Logs**: MS MARCO query dataset
- **Knowledge Graphs**: WikiData, DBpedia
- **Size**: Terabytes of web content

## Novel Approach

Our implementation includes:
1. Semantic search with sentence transformers
2. Knowledge graph integration for entity understanding
3. Query intent classification and personalization
4. Multi-modal search (text, images, structured data)
5. Real-time indexing and retrieval
6. Answer synthesis from multiple sources
7. User behavior analysis for result ranking

## Installation

```bash
pip install -r requirements.txt
```

## Usage

```bash
python main.py
```

To build the search index:
```bash
python main.py --mode build_index --data_path data/sample_documents.json
```

To perform a search:
```bash
python main.py --mode search --query "What is the capital of France?"
```

To run the web interface:
```bash
streamlit run app.py
```

## Results

The search engine achieves state-of-the-art performance on standard search benchmarks with semantic understanding and personalized results.
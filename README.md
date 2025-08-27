# GFG 21 Days Challenge

Welcome to the GFG 21 Days Challenge - a comprehensive portfolio of 21 cutting-edge projects spanning Machine Learning (ML), Deep Learning (DL), and Generative AI (GenAI). This repository showcases the latest advancements in AI with a focus on innovation, real-world applications, and technical excellence.

## Challenge Overview

This challenge is designed to provide a structured learning path covering:
- Python & Data Science essentials
- Core Machine Learning techniques
- Deep Learning fundamentals (CNNs, transfer learning, neural style transfer, time-series forecasting)
- Hugging Face pipelines and custom GPT models
- Generative AI workflows (OCR automation, text-to-SQL, intelligent search engines)
- Real-world RAG chatbots, AI browser agents, and autonomous research tools
- Agentic AI concepts for market analysts, workflow pipelines, and multi-agent systems

## Project Portfolio

The challenge consists of 21 deployable projects across three weeks:

### Week 1: Machine Learning Projects
1. [Titanic Survival Prediction (ML)](01-titanic-survival-prediction/)
2. [Building a Digit Recognizer from Scratch](02-digit-recognizer/)
3. [Real-Time Object Detection (DL)](03-real-time-object-detection/)

### Week 2: Deep Learning Projects
4. [Fast-Tracking Image Classification with Transfer Learning](04-image-classification-transfer/)
5. [Generating Art with Neural Style Transfer](05-neural-style-transfer/)
6. [Applying Deep Learning to Time Series Data](06-time-series-deep-learning/)
7. [One-Line Solutions with Hugging Face Pipelines](07-hugging-face-pipelines/)
8. [Building a Real-Time Object Detector](08-custom-text-generation/)

### Week 3: Generative AI & Agentic AI
9. [Building a Natural Language to SQL Generator](09-nl-to-sql/)
10. [Intelligent Document Automation: Building a Smart OCR Bot](10-smart-ocr-bot/)
11. [Build Your Own Intelligent Internet Search Engine](11-intelligent-search-engine/)
12. [Building an AI Browser Agent](12-ai-browser-agent/)
13. [Building a Powerful RAG Chatbot](13-rag-knowledge-chatbot/)
14. [Building AI Agents for Deep Research](14-ai-research-agents/)
15. [Autonomous Market Analyst with AI Agents](15-autonomous-market-analyst/)
16. [Building an AI-Powered Newsletter Pipeline on n8n](16-ai-newsletter-pipeline/)

### Additional Specialized Projects
17. [Netflix Content Strategy Analysis](17-netflix-content-strategy/)
18. [Time Series Forecasting for Energy Demand](18-energy-demand-forecasting/)
19. [Custom Text Generation Engine (Mini-GPT)](19-custom-text-generation-engine/)
20. [RAG-powered Knowledge Base Chatbot](20-rag-knowledge-base-chatbot/)
21. [AI Browser Agent for Web Automation](21-ai-browser-agent-web/)

## Getting Started

Each project directory contains:
- `README.md` - Detailed project documentation
- `main.py` - Entry point for the project
- `requirements.txt` - Dependencies
- `src/` - Source code
- `data/` - Data files (when applicable)
- `models/` - Trained models (when applicable)
- `notebooks/` - Jupyter notebooks for exploration
- `Dockerfile` - Containerization configuration

## Prerequisites

- Python 3.8+
- Conda or virtualenv
- Git
- Docker (for containerized deployment)

## Installation

```bash
# Clone the repository
git clone https://github.com/YOUR_USERNAME/GFG-21-Days-Challenge.git
cd GFG-21-Days-Challenge

# Create virtual environment
conda create -n gfg-challenge python=3.9
conda activate gfg-challenge

# Install dependencies for a specific project
cd 01-titanic-survival-prediction
pip install -r requirements.txt
```

## Usage

Each project can be run independently:

```bash
cd 01-titanic-survival-prediction
python main.py
```

Or using Docker:

```bash
cd 01-titanic-survival-prediction
docker build -t gfg-titanic .
docker run gfg-titanic
```

## Contributing

Please read [CONTRIBUTING.md](CONTRIBUTING.md) for details on our code of conduct and the process for submitting pull requests.

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## Acknowledgments

- Datasets provided by Kaggle, Hugging Face, and other open-source communities
- Inspired by real-world applications and cutting-edge research
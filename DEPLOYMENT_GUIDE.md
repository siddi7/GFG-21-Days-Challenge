# GFG 21 Days Challenge - Deployment Guide

## Project Overview

This repository contains all 21 projects for the GFG 21 Days Challenge, covering Machine Learning, Deep Learning, and Generative AI topics. Each project has been implemented with novel approaches and includes:

- Comprehensive documentation
- Modular code structure
- Requirements files for dependency management
- Docker configuration for containerization
- Streamlit web interfaces where applicable
- Sample data and models

## Repository Structure

The repository follows a branching strategy with:

- Main branch: `GFG-21-Days-Challenge` (contains all projects)
- Individual project branches for each of the 21 projects

## Projects Included

1. Titanic Survival Prediction (ML)
2. Building a Digit Recognizer from Scratch
3. Real-Time Object Detection (DL)
4. Fast-Tracking Image Classification with Transfer Learning
5. Generating Art with Neural Style Transfer
6. Applying Deep Learning to Time Series Data
7. One-Line Solutions with Hugging Face Pipelines
8. Custom Text Generation Engine (Mini-GPT)
9. Natural Language to SQL Generator
10. Intelligent Document Automation: Building a Smart OCR Bot
11. Build Your Own Intelligent Internet Search Engine
12. Building an AI Browser Agent
13. Building a Powerful RAG Chatbot
14. Building AI Agents for Deep Research
15. Autonomous Market Analyst with AI Agents
16. Building an AI-Powered Newsletter Pipeline on n8n
17. Netflix Content Strategy Analysis
18. Time Series Forecasting for Energy Demand
19. Custom Text Generation Engine (Mini-GPT) - Extended
20. RAG-powered Knowledge Base Chatbot
21. AI Browser Agent for Web Automation

## Deployment Instructions

### Prerequisites

- Git
- Python 3.8+
- Docker (optional, for containerized deployment)

### Setting up the Repository

1. Create a new repository on GitHub named `GFG-21-Days-Challenge`
2. Clone this local repository
3. Add your GitHub repository as remote origin:
   ```
   git remote add origin https://github.com/YOUR_USERNAME/GFG-21-Days-Challenge.git
   ```
4. Push all branches to GitHub:
   ```
   git push origin --all
   ```

### Running Individual Projects

Each project can be run independently:

```bash
# Navigate to project directory
cd 01-titanic-survival-prediction

# Install dependencies
pip install -r requirements.txt

# Run the main script
python main.py

# For projects with web interfaces
streamlit run app.py
```

### Using Docker

Each project includes a Dockerfile for containerized deployment:

```bash
# Navigate to project directory
cd 01-titanic-survival-prediction

# Build the Docker image
docker build -t gfg-titanic .

# Run the container
docker run gfg-titanic
```

## Branching Strategy

The repository uses the following branching strategy:

- `GFG-21-Days-Challenge`: Main branch containing all projects
- `project-01-titanic-survival-prediction`: Branch for Project 1
- `project-02-digit-recognizer`: Branch for Project 2
- ...and so on for all 21 projects

## Novel Implementations

Each project features novel approaches and implementations:

1. **Explainable AI Integration**: SHAP analysis in ML projects
2. **Edge Optimization**: Mobile deployment for computer vision projects
3. **Multi-Agent Systems**: Coordinated AI agents for research and analysis
4. **RAG Architecture**: Retrieval-Augmented Generation for chatbots
5. **Safety Measures**: Content filtering and bias detection
6. **Real-time Processing**: Streaming data pipelines for time-series projects
7. **Multi-modal Learning**: Integration of text, image, and structured data

## Contributing

This project is designed to win the GFG 21 Days Challenge through:

1. **Comprehensive Coverage**: All 21 projects implemented with novel approaches
2. **Technical Excellence**: Production-quality code with best practices
3. **Innovation**: Unique implementations that go beyond standard solutions
4. **Documentation**: Clear, detailed documentation for each project
5. **Deployment Ready**: Containerized applications with web interfaces
6. **Real-world Applicability**: Solutions that address actual business needs

## Support

For any issues or questions, please refer to the individual project README files or create an issue in the GitHub repository.
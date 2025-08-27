# GitHub Deployment Instructions for GFG 21 Days Challenge

## Repository Overview

This repository contains all 21 projects for the GFG 21 Days Challenge, covering Machine Learning, Deep Learning, and Generative AI topics. Each project has been implemented with novel approaches and includes comprehensive documentation.

## Manual GitHub Setup Instructions

Since automatic repository creation is failing due to permission issues, please follow these manual steps:

### Step 1: Create Repository on GitHub

1. Go to https://github.com/new
2. Set repository name to: `GFG-21-Days-Challenge`
3. Set visibility to: Public
4. Do NOT initialize with a README
5. Do NOT add .gitignore or license
6. Click "Create repository"

### Step 2: Push Code to GitHub

After creating the repository, run these commands in your terminal:

```bash
# Navigate to your project directory
cd /path/to/GFG-21-Days-Challenge

# Add the remote origin (replace YOUR_USERNAME with your actual GitHub username)
git remote add origin https://github.com/YOUR_USERNAME/GFG-21-Days-Challenge.git

# Push all branches to GitHub
git push origin --all
```

### Step 3: Verify Deployment

1. Visit your repository on GitHub: https://github.com/YOUR_USERNAME/GFG-21-Days-Challenge
2. Verify that all 21 project branches are present
3. Check that the main branch contains all projects
4. Verify that each project directory has the proper structure

## Repository Structure

The repository follows a branching strategy with:

- Main branch: `GFG-21-Days-Challenge` (contains all projects)
- Individual project branches for each of the 21 projects:
  - `project-01-titanic-survival-prediction`
  - `project-02-digit-recognizer`
  - `project-03-real-time-object-detection`
  - ...and so on for all 21 projects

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

## Troubleshooting

If you encounter any issues:

1. **Authentication Issues**: 
   - Make sure you're logged into GitHub CLI: `gh auth login`
   - Or use HTTPS with username/password: `git remote set-url origin https://username:token@github.com/username/repository.git`

2. **Permission Denied**:
   - Ensure your GitHub token has the necessary permissions (repo scope)
   - Check that you're pushing to a repository under your own account

3. **Branch Name Issues**:
   - All branch names are valid and follow Git naming conventions
   - If you encounter issues, you can rename branches locally before pushing

## Support

For any issues or questions, please refer to the individual project README files or create an issue in the GitHub repository.
#!/bin/bash

# Script to execute the GitHub CLI manual process
# This script guides you through the GitHub CLI process step by step

echo "=== GitHub CLI Manual Process for GFG 21 Days Challenge ==="
echo ""

# Check if GitHub CLI is installed
if ! command -v gh &> /dev/null
then
    echo "Error: GitHub CLI is not installed."
    echo "Please install it from: https://cli.github.com/"
    exit 1
fi

echo "✓ GitHub CLI is installed"
echo ""

# Check if we're in the right directory
if [ ! -d ".git" ]; then
    echo "Error: This doesn't appear to be a git repository."
    echo "Please run this script from the GFG-21-Days-Challenge directory."
    exit 1
fi

echo "✓ Git repository found"
echo ""

# Step 1: Check authentication status
echo "Step 1: Checking GitHub CLI authentication status..."
echo "Running: gh auth status"
echo ""
gh auth status
echo ""

# Ask user if they want to authenticate
echo "Do you need to authenticate with GitHub CLI?"
echo "1. Yes - Run authentication process"
echo "2. No - Continue with repository creation"
echo ""

read -p "Enter your choice (1 or 2): " auth_choice

if [ "$auth_choice" == "1" ]; then
    echo "Running: gh auth login"
    echo "Follow the prompts to authenticate..."
    echo ""
    gh auth login
    echo ""
    
    # Check authentication again
    echo "Checking authentication status after login..."
    gh auth status
    echo ""
fi

# Step 2: Create repository
echo "Step 2: Creating repository..."
echo "Running: gh repo create GFG-21-Days-Challenge --public --clone=false --description \"Complete portfolio of 21 cutting-edge ML/DL/GenAI projects for the GFG 21 Days Challenge\" --enable-issues=true --enable-wiki=false"
echo ""
gh repo create GFG-21-Days-Challenge --public --clone=false --description "Complete portfolio of 21 cutting-edge ML/DL/GenAI projects for the GFG 21 Days Challenge" --enable-issues=true --enable-wiki=false
echo ""

# Step 3: Push all branches
echo "Step 3: Pushing all branches..."
echo "Running: git push origin --all"
echo ""
git push origin --all
echo ""

# Step 4: Verify
echo "Step 4: Verifying push..."
echo "Running: git branch -r"
echo ""
git branch -r
echo ""

# Final instructions
echo "=== Process Complete ==="
echo ""
echo "Your repository should now be available at:"
echo "https://github.com/$(gh auth status | grep 'Logged in to github.com as' | awk '{print $7}')/GFG-21-Days-Challenge"
echo ""
echo "You can view it in your browser by running:"
echo "gh repo view --web"
echo ""
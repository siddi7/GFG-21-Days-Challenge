#!/bin/bash

# Manual Push Script for GFG 21 Days Challenge
# This script guides you through the manual push process

echo "=== GFG 21 Days Challenge Manual Push Script ==="
echo ""

# Check if we're in the right directory
if [ ! -d ".git" ]; then
    echo "Error: This doesn't appear to be a git repository."
    echo "Please run this script from the GFG-21-Days-Challenge directory."
    exit 1
fi

echo "Current directory: $(pwd)"
echo ""

# Check git status
echo "Checking git status..."
git status --porcelain
echo ""

# Add all files if needed
echo "Adding all files to git..."
git add .
echo ""

# Commit if needed
echo "Creating final commit..."
git commit -m "Finalize all 21 projects for GFG 21 Days Challenge"
echo ""

# Set remote origin
echo "Setting remote origin..."
git remote remove origin 2>/dev/null
git remote add origin https://github.com/siddi7/GFG-21-Days-Challenge.git
echo ""

# Show remote
echo "Remote configuration:"
git remote -v
echo ""

# Instructions for manual push
echo "=== Manual Push Instructions ==="
echo ""
echo "1. First, create the repository on GitHub:"
echo "   - Go to https://github.com/new"
echo "   - Repository name: GFG-21-Days-Challenge"
echo "   - Public"
echo "   - Leave all checkboxes unchecked"
echo "   - Click 'Create repository'"
echo ""
echo "2. After creating the repository, run these commands:"
echo "   git push -u origin GFG-21-Days-Challenge"
echo "   git push origin --all"
echo ""
echo "3. When prompted for authentication:"
echo "   - Enter your GitHub username"
echo "   - Enter your GitHub password or personal access token"
echo ""
echo "4. Visit your repository at: https://github.com/siddi7/GFG-21-Days-Challenge"
echo "   to verify that all branches have been pushed successfully."
echo ""
echo "Press Enter to continue..."
read
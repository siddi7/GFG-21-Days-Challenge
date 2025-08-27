#!/bin/bash

# Script to push to GitHub after repository creation
# GFG 21 Days Challenge

echo "=== Pushing GFG 21 Days Challenge to GitHub ==="
echo ""

echo "Make sure you've created the repository on GitHub first:"
echo "1. Go to https://github.com/new"
echo "2. Repository name: GFG-21-Days-Challenge"
echo "3. Public"
echo "4. Leave all checkboxes unchecked"
echo "5. Click \"Create repository\""
echo ""

read -p "Press Enter to continue after creating the repository..."

echo "Pushing main branch..."
git push -u origin GFG-21-Days-Challenge

echo ""
echo "Pushing all branches..."
git push origin --all

echo ""
echo "=== Push Complete ==="
echo "Visit: https://github.com/siddi7/GFG-21-Days-Challenge"
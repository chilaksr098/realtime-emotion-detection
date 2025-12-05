#!/bin/bash

# Script to push emotion detection project to GitHub

echo "=========================================="
echo "🚀 Push to GitHub"
echo "=========================================="
echo ""

# Check if remote is already set
if git remote -v | grep -q "origin"; then
    echo "✓ Remote 'origin' already exists"
    git remote -v
else
    echo "📝 Setting up GitHub remote..."
    echo ""
    echo "Please provide your GitHub repository URL:"
    echo "  Example: https://github.com/yourusername/emotion_detection.git"
    echo "  Or: git@github.com:yourusername/emotion_detection.git"
    echo ""
    read -p "GitHub repository URL: " repo_url
    
    if [ -z "$repo_url" ]; then
        echo "❌ No URL provided. Exiting."
        exit 1
    fi
    
    git remote add origin "$repo_url"
    echo "✓ Remote added: $repo_url"
fi

echo ""
echo "📤 Pushing to GitHub..."
echo ""

# Push to main branch
git branch -M main
git push -u origin main

if [ $? -eq 0 ]; then
    echo ""
    echo "=========================================="
    echo "✅ Successfully pushed to GitHub!"
    echo "=========================================="
else
    echo ""
    echo "=========================================="
    echo "❌ Push failed. Common issues:"
    echo "=========================================="
    echo "1. Repository doesn't exist on GitHub"
    echo "   → Create it at: https://github.com/new"
    echo ""
    echo "2. Authentication required"
    echo "   → Use: gh auth login"
    echo "   → Or set up SSH keys"
    echo ""
    echo "3. Branch name mismatch"
    echo "   → Check your default branch on GitHub"
fi


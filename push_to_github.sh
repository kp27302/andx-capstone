#!/bin/bash
# Script to push Crypto GRU Trading Agent to GitHub

echo "========================================"
echo "Pushing Crypto GRU Trading Agent to GitHub"
echo "========================================"
echo

# Check if Git is installed
if ! command -v git &> /dev/null; then
    echo "ERROR: Git is not installed!"
    echo "Please install Git: https://git-scm.com/downloads"
    exit 1
fi

echo "[1/6] Checking Git installation..."
git --version
echo "OK: Git is installed"
echo

# Navigate to script directory
cd "$(dirname "$0")"

echo "[2/6] Initializing Git repository..."
if [ ! -d ".git" ]; then
    git init
    echo "OK: Repository initialized"
else
    echo "OK: Repository already exists"
fi
echo

echo "[3/6] Adding all files..."
git add .
echo "OK: Files added"
echo

echo "[4/6] Creating commit..."
git commit -m "Initial commit: Crypto GRU Trading Agent with CrewAI, Mem0, and TOON format" 2>/dev/null
if [ $? -eq 0 ]; then
    echo "OK: Commit created"
else
    echo "WARNING: No changes to commit or commit already exists"
fi
echo

echo "[5/6] Configuring remote repository..."
git remote remove origin 2>/dev/null
git remote add origin https://github.com/kp27302/Test-Xore.git
echo "OK: Remote repository configured"
echo

echo "[6/6] Pushing to GitHub..."
echo "NOTE: You may be prompted for GitHub credentials"
echo "      Use your username and a Personal Access Token"
echo

git branch -M main 2>/dev/null
git push -u origin main

if [ $? -eq 0 ]; then
    echo
    echo "========================================"
    echo "SUCCESS! Code pushed to GitHub"
    echo "========================================"
    echo "Repository: https://github.com/kp27302/Test-Xore"
    echo
else
    echo
    echo "ERROR: Push failed!"
    echo
    echo "Possible issues:"
    echo "- Repository doesn't exist on GitHub (create it first)"
    echo "- Authentication failed (use Personal Access Token)"
    echo "- Network connection issue"
    echo
    echo "Create Personal Access Token at:"
    echo "https://github.com/settings/tokens"
    echo
fi


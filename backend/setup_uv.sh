#!/bin/bash
# Setup script for Crypto GRU Trading Agent using uv

set -e

echo "=========================================="
echo "Crypto GRU Trading Agent - UV Setup"
echo "=========================================="

# Check if uv is installed
if ! command -v uv &> /dev/null; then
    echo "❌ uv is not installed"
    echo "Please install uv: https://github.com/astral-sh/uv"
    echo "  curl -LsSf https://astral.sh/uv/install.sh | sh"
    exit 1
fi

echo "✅ uv is installed"

# Create virtual environment
echo ""
echo "Creating virtual environment..."
uv venv .venv

# Activate virtual environment
source .venv/bin/activate

# Install packages
echo ""
echo "Installing packages from requirements.txt..."
uv pip install -r requirements.txt

echo ""
echo "✅ Setup complete!"
echo ""
echo "To activate the environment:"
echo "  source .venv/bin/activate"
echo ""
echo "To start the server:"
echo "  uvicorn main:app --reload"


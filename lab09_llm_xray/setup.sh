#!/bin/bash

echo "Starting Setup for LLM X-Ray Lab..."

# Check if kaggle is installed, if not, attempt to download it
if ! command -v kaggle &> /dev/null
then
    echo "Kaggle CLI could not be found. Please install it using: pip install kaggle"
    echo "Make sure you have placed your kaggle.json token in ~/.kaggle/"
    exit 1
fi

echo "Downloading Dataset..."
# Download to the data directory
mkdir -p ./data
cd ./data
kaggle datasets download -d raddar/chest-xrays-indiana-university
echo "Unzipping Dataset..."
unzip -q chest-xrays-indiana-university.zip
cd ..

echo "Setting up Ollama and Model..."
# Check if ollama is installed
if ! command -v ollama &> /dev/null
then
    echo "Ollama is not installed. Installing..."
    curl -fsSL https://ollama.com/install.sh | sh
fi

echo "Pulling LLaMA 3.1 8B Model..."
ollama pull llama3.1:8b

echo "Setup Complete! You can now run python main.py"

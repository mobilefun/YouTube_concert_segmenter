#!/bin/bash

# YouTube Song Segmenter Setup Script
# This script sets up the environment and installs dependencies

echo "🎵 YouTube Song Segmenter Setup"
echo "================================"

# Check Python version
python_version=$(python3 -c 'import sys; print(".".join(map(str, sys.version_info[:2])))')
echo "🐍 Python version: $python_version"

if [[ "$python_version" < "3.8" ]]; then
    echo "❌ Error: Python 3.8+ required"
    exit 1
fi

# Check if pip is available
if ! command -v pip3 &> /dev/null; then
    echo "❌ Error: pip3 not found"
    exit 1
fi

# Install Python dependencies
echo "📦 Installing Python dependencies..."
pip3 install -r requirements.txt

# Check FFmpeg
if command -v ffmpeg &> /dev/null; then
    echo "✅ FFmpeg found"
else
    echo "⚠️  FFmpeg not found - installing..."
    
    # Install FFmpeg based on OS
    if [[ "$OSTYPE" == "linux-gnu"* ]]; then
        sudo apt update && sudo apt install -y ffmpeg
    elif [[ "$OSTYPE" == "darwin"* ]]; then
        if command -v brew &> /dev/null; then
            brew install ffmpeg
        else
            echo "❌ Please install Homebrew first: https://brew.sh"
            echo "   Then run: brew install ffmpeg"
            exit 1
        fi
    else
        echo "❌ Please install FFmpeg manually: https://ffmpeg.org/download.html"
        exit 1
    fi
fi

# Check for OpenAI API key
if [[ -z "${OPENAI_API_KEY}" ]]; then
    echo "⚠️  OpenAI API key not set as environment variable"
    echo "   You can set it with: export OPENAI_API_KEY='your-key-here'"
    echo "   Or use --api-key when running the script"
else
    echo "✅ OpenAI API key found"
fi

echo ""
echo "🎉 Setup complete!"
echo ""
echo "Usage examples:"
echo "  python3 main.py \"https://www.youtube.com/watch?v=VIDEO_ID\""
echo "  python3 main.py \"https://youtu.be/VIDEO_ID\" --output my_songs.txt"
echo ""
echo "For help: python3 main.py --help"
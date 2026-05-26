#!/bin/bash
# setup_colab.sh - Script to automate environment setup in Colab or Linux environment
set -e

echo "=== Polyglot Environment Setup starting ==="

# Install system dependencies (sndfile, ffmpeg)
echo "Installing system packages..."
sudo apt-get update && sudo apt-get install -y libsndfile1 ffmpeg poppler-utils || echo "Non-sudo environment or system package install failed, proceeding..."

# Install pip dependencies
echo "Installing Python dependencies from requirements.txt..."
pip install -r requirements.txt

# Run Python script to install pre-built llama-cpp-python and map llama-server
echo "Configuring pre-compiled llama-server..."
python3 -c '
import os, subprocess, shutil, sys

BUILD_DIR = "/content/llama.cpp"
BIN       = f"{BUILD_DIR}/build/bin/llama-server"

if os.path.exists(BIN):
    print(f"✅ llama-server binary already available at {BIN}")
else:
    if os.path.exists(BUILD_DIR):
        shutil.rmtree(BUILD_DIR)
        
    print("Installing pre-built llama-cpp binaries with CUDA support...")
    # Installs the pre-built wheels matching CUDA 12
    try:
        subprocess.run([
            sys.executable, "-m", "pip", "install", "llama-cpp-python",
            "--extra-index-url", "https://abetlen.github.io/llama-cpp-python/whl/cu122"
        ], check=True)
    except Exception as e:
        print("Failed to install GPU wheel, falling back to standard install:", e)
        subprocess.run([sys.executable, "-m", "pip", "install", "llama-cpp-python"], check=True)
    
    # Locate the pip-installed llama-server binary
    import llama_cpp
    pkg_dir = os.path.dirname(llama_cpp.__file__)
    server_bin_source = os.path.join(pkg_dir, "server", "__main__.py")
    
    # Recreate expected folder architecture
    os.makedirs(os.path.dirname(BIN), exist_ok=True)
    
    # Create a lightweight shell script wrapped precisely where your BIN expects it
    with open(BIN, "w") as f:
        f.write(f"#!/bin/bash\npython3 {server_bin_source} \"\$@\"\n")
        
    os.chmod(BIN, 0o755)
    print(f"✅ llama-server mocked and mapped to expected location: {BIN}")
'

# Create directories
echo "Creating project directories..."
mkdir -p models datasets static src notebook

# Download Gemma-4-2B GGUF Model using Hugging Face CLI
echo "Downloading Google Gemma 4 E2B Instruct Q4_K_M GGUF model..."
huggingface-cli download bartowski/google_gemma-4-E2B-it-GGUF --include "*Q4_K_M.gguf" --local-dir ./models --local-dir-use-symlinks False

# Rename/symlink the downloaded file to the expected model name
if [ -f "./models/google_gemma-4-E2B-it-Q4_K_M.gguf" ]; then
    mv "./models/google_gemma-4-E2B-it-Q4_K_M.gguf" "./models/gemma-4-2b-it-q4.gguf"
    echo "Gemma model downloaded and saved to models/gemma-4-2b-it-q4.gguf"
elif [ -f "./models/google_gemma-4-e2b-it-q4_k_m.gguf" ]; then
    mv "./models/google_gemma-4-e2b-it-q4_k_m.gguf" "./models/gemma-4-2b-it-q4.gguf"
    echo "Gemma model downloaded and saved to models/gemma-4-2b-it-q4.gguf"
else
    # Check if a model file containing Q4_K_M exists and rename it
    MFILE=$(find ./models -name "*Q4_K_M.gguf" | head -n 1)
    if [ ! -z "$MFILE" ]; then
        mv "$MFILE" "./models/gemma-4-2b-it-q4.gguf"
        echo "Found and moved $MFILE to models/gemma-4-2b-it-q4.gguf"
    else
        echo "⚠️ Gemma GGUF model file not found in ./models, download might have failed or filename differs."
    fi
fi

# Download Silero VAD v5 ONNX model if not present
echo "Downloading Silero VAD v5 ONNX model..."
if [ ! -f "./models/silero_vad.onnx" ]; then
    curl -L -o ./models/silero_vad.onnx https://github.com/snakers4/silero-vad/raw/master/src/silero_vad/data/silero_vad.onnx || \
    wget -O ./models/silero_vad.onnx https://github.com/snakers4/silero-vad/raw/master/src/silero_vad/data/silero_vad.onnx || \
    echo "⚠️ Failed to download VAD model, will download dynamically at runtime."
fi

echo "=== Polyglot Environment Setup completed successfully ==="

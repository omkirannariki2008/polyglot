# Polyglot Real-Time Voice Agent

Polyglot is an open-source, ultra-low-latency, real-time multilingual voice assistant. It detects when a user switches languages mid-conversation (English, Hindi, Spanish) and immediately responds in the new language while keeping the conversation history context fully intact.

## Key Features
- **In-Memory Audio Decoding**: Raw WebM/Opus input chunks are decoded directly using Python `av` (PyAV) to avoid the overhead of subprocess FFmpeg calls.
- **Ultra-Low Latency VAD**: Runs Silero VAD v5 ONNX model on CPU (avoiding GPU transfer overhead) with a single-state tensor.
- **Fast Multilingual ASR**: Powered by `faster-whisper` using a pre-converted CTranslate2 `large-v3-turbo` model with Tensor Core mixed precision (`int8_float16`).
- **GIL-Free LLM Serving**: Runs Gemma 4 2B Instruct quantized GGUF on `llama.cpp` serving via an isolated background process to bypass Python GIL limitations.
- **Asynchronous Sentence-Level TTS**: Splits LLM output stream into sentences and synthesizes them in parallel using `Supertonic` 3.0.0, sorting output chunks sequentially.

## Folder Structure
```
polyglot/
    ├── notebook/
    │   └── polyglot_colab.ipynb       ← Executable Google Colab script
    ├── src/
    │   ├── __init__.py
    │   ├── pipeline.py                ← Main asynchronous event loop
    │   ├── vad.py                     ← Silero VAD v5 CPU engine
    │   ├── asr.py                     ← faster-whisper CTranslate2 setup
    │   ├── llm.py                     ← llama.cpp interaction wrappers
    │   ├── tts.py                     ← Supertonic 3 engine controller
    │   ├── lang_id.py                 ← GlotLID v3 fallback processor
    │   └── metrics.py                 ← Performance tracking utilities
    ├── static/
    │   └── index.html                 ← Frontend user interface
    ├── datasets/
    │   ├── scenario_1_en.wav          ← English test file
    │   ├── scenario_2_es.wav          ← Spanish test file
    │   └── scenario_4_code.wav        ← Code-switched (Hinglish) test file
    ├── requirements.txt               ← Pinned dependencies
    ├── setup_colab.sh                 ← Orchestrated environment installation script
    └── README.md                      ← This document
```

## Setup & Installation

1. Make the installation script executable and run it:
   ```bash
   chmod +x setup_colab.sh
   ./setup_colab.sh
   ```

2. Run the pipeline test script to verify components:
   ```bash
   python3 test_pipeline.py
   ```

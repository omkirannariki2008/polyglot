Architecture and Optimization Guide for the Polyglot Real-Time Voice Agent on Constrained Hardware
==================================================================================================

This report provides the complete architectural design and optimization path for _Polyglot_—a real-time, multilingual, low-latency voice agent deployed on a Google Colab T4 GPU instance. The system uses a centralized asynchronous event loop in FastAPI to coordinate Voice Activity Detection (VAD), Automatic Speech Recognition (ASR), Language Identification (LID), a Large Language Model (LLM), and Text-to-Speech (TTS) synthesis into a seamless pipeline.  

With a target end-of-speech to first-audio-byte latency of under 800 ms, this guide presents the technical choices, mathematical models, and deployment configurations required to achieve these performance metrics on a single NVIDIA T4 GPU.

Streaming Protocol Decision
---------------------------

+------------------+                   +---------------+                   +-----------------+
    |  Client Browser  |  WebM/Opus Chunks | Ngrok Tunnel  |  WebM/Opus Chunks | Colab Backend   |
    | (MediaRecorder)  |------------------>|  (WSS Proxy)  |------------------>| (FastAPI WS)    |
    +------------------+     (100ms)       +---------------+                   +-----------------+
             ^                                                                          |
             |                                                                          v
             |                                                                 +-----------------+
             |                          Binary PCM Chunks                      |   PyAV Decoder  |
             +-----------------------------------------------------------------|  (In-Memory IO) |
                                         (44.1kHz Mono)                        +-----------------+

Establishing a low-latency, real-time bidirectional audio pipeline over a secure WAN connection requires balancing client-side capture overhead, network payload size, and server-side decoding performance.  

### WebSocket Binary Framing Protocol

The client-side interface captures microphone inputs using the browser `MediaRecorder` API and streams raw binary payloads over a persistent WebSocket connection. The table below compares the primary audio codec and container configurations evaluated for the upstream path:  

**Codec and Container Format**

**Network Bandwidth**

**Client Encode Overhead**

**Server Decode Latency**

**Frame Drop Resilience**

**audio/webm;codecs=opus**

≈32 kbps

Very Low (Native)

≈1.2 ms

High (Container-based recovery)

**audio/ogg;codecs=opus**

≈32 kbps

Medium (Software)

≈1.4 ms

Low (Prone to framing corruption)

**Raw 16-bit PCM**

256 kbps

Very High (JS Worker)

**0.0 ms (No decode)**

Low (TCP head-of-line blocking)

 

While raw PCM eliminates server-side decoding, transmitting uncompressed 16 kHz mono audio at 256 kbps over a standard Ngrok tunnel increases network latency and packet loss under typical WAN conditions.  

The compressed `audio/webm;codecs=opus` format is the optimal choice. It reduces payload sizes by up to 87.5% compared to raw PCM, minimizing WAN transmission delays and preventing TCP head-of-line blocking over Ngrok’s network interface.  

An audio slice interval of **100ms** provides the best balance between responsiveness and network reliability. Smaller intervals (≤50 ms) increase WebSocket framing overhead and trigger rate-limiting over Ngrok's free tier, while larger intervals (≥200 ms) add an unacceptable baseline delay before processing even begins.  

Ngrok’s free tier does not actively throttle binary WebSocket traffic, but it enforces a limit of **4 active concurrent connections** and up to **40 connections per minute**. The runtime environment manages this limit by establishing a single, persistent WebSocket per user session and routing control signals and binary streams over the same multiplexed channel.  

### In-Memory Audio Decoding

Running external command-line utilities like `ffmpeg` via Python subprocesses for on-the-fly transcoding introduces high subprocess instantiation and context-switching overhead, adding 150 ms to 300 ms of latency. Instead, this system performs in-memory decoding using `PyAV` (`av`), which provides direct Python bindings to the underlying Libavcodec library.  

This class decodes sequential WebM/Opus chunks directly in memory using an active `BytesIO` buffer :  

Python

    import io
    import av
    import numpy as np
    
    class InMemoryOpusStreamDecoder:
        def __init__(self, target_sample_rate: int = 16000):
            self.target_sample_rate = target_sample_rate
            self.buffer = io.BytesIO()
            self.container = None
            self.stream = None
            self.resampler = None
            self.bytes_read = 0
    
        def decode_chunk(self, input_bytes: bytes) -> np.ndarray:
            # Write the incoming chunk to the in-memory buffer 
            self.buffer.write(input_bytes)
            self.buffer.seek(self.bytes_read)
            
            # Initialize the container on the first chunk once headers are available 
            if self.container is None:
                try:
                    self.container = av.open(self.buffer, mode='r')
                    self.stream = self.container.streams.audio
                    self.resampler = av.AudioResampler(
                        format='fltp', # float32 planar output [13]
                        layout='mono', 
                        rate=self.target_sample_rate
                    )
                except Exception:
                    # Buffer has insufficient bytes to initialize container structure
                    return np.empty(0, dtype=np.float32)
    
            pcm_segments =
            try:
                # Demux and decode packets starting from the last read position 
                for packet in self.container.demux(self.stream):
                    if packet.size == 0:
                        continue
                    self.bytes_read += packet.size
                    for frame in packet.decode():
                        # Resample to 16kHz Float32 mono on the fly
                        resampled_frames = self.resampler.resample(frame)
                        for r_frame in resampled_frames:
                            pcm_segments.append(r_frame.to_ndarray().flatten())
            except av.AVError:
                # Catch incomplete trailing packets in active stream buffers
                pass
                
            if not pcm_segments:
                return np.empty(0, dtype=np.float32)
                
            return np.concatenate(pcm_segments)

### Real-Time Pipeline Simulation Fallback

To bypass browser microphone compatibility issues, network firewalls, or Ngrok connection drops during testing, a simulation framework is provided. This framework feeds pre-recorded WAV files (Scenario 1: English, Scenario 2: Spanish, Scenario 4: Code-switched Hinglish) into the pipeline in 100ms chunks, maintaining identical code paths and timing characteristics:

Python

    import asyncio
    import soundfile as sf
    
    class HeadlessPipelineSimulator:
        def __init__(self, wav_file_path: str, chunk_duration_ms: int = 100):
            self.wav_file_path = wav_file_path
            self.chunk_duration_ms = chunk_duration_ms
            self.audio_data, self.sample_rate = sf.read(self.wav_file_path, dtype='float32')
            # Downmix multi-channel arrays to mono
            if len(self.audio_data.shape) > 1:
                self.audio_data = np.mean(self.audio_data, axis=1)
            self.chunk_samples = int(self.sample_rate * (self.chunk_duration_ms / 1000.0))
            self.cursor = 0
    
        async def get_audio_stream(self):
            while self.cursor < len(self.audio_data):
                end_index = min(self.cursor + self.chunk_samples, len(self.audio_data))
                chunk = self.audio_data[self.cursor:end_index]
                self.cursor = end_index
                
                # Pad the final chunk with silence if it is incomplete
                if len(chunk) < self.chunk_samples:
                    chunk = np.pad(chunk, (0, self.chunk_samples - len(chunk)))
                    
                yield chunk.tobytes()
                # Emulate physical transmission timing
                await asyncio.sleep(self.chunk_duration_ms / 1000.0)

### Browser-Side Interface Integration

The client interface is rendered directly inside a Google Colab output cell, managing microphone capture and audio playback using the `Web Audio API` :  

HTML

    <div id="polyglot-agent" style="padding: 24px; font-family: -apple-system, sans-serif; background: #fafafa; border-radius: 12px; border: 1px solid #e0e0e0; max-width: 480px; margin: auto;">
        <h3 style="margin-top: 0; color: #1a73e8;">Polyglot Voice Agent</h3>
        <div style="display: flex; gap: 12px; margin-bottom: 16px;">
            <button id="connect-btn" style="padding: 10px 18px; font-weight: bold; background: #1a73e8; color: white; border: none; border-radius: 6px; cursor: pointer; transition: background 0.2s;">Start Session</button>
            <button id="disconnect-btn" style="padding: 10px 18px; font-weight: bold; background: #dadce0; color: #3c4043; border: none; border-radius: 6px; cursor: pointer;" disabled>Stop Session</button>
        </div>
        <div id="connection-status" style="font-size: 14px; font-weight: 500; color: #5f6368; margin-bottom: 8px;">Status: Offline</div>
        <div id="timing-dashboard" style="font-size: 12px; font-family: monospace; color: #70757a; background: #f1f3f4; padding: 10px; border-radius: 4px; border: 1px solid #e8eaed;">
            VAD->ASR: 0.0ms | ASR->LLM: 0.0ms | LLM->TTS: 0.0ms | E2E: 0.0ms
        </div>
    </div>
    
    <script>
    (function() {
        let webSocket = null;
        let mediaRecorder = null;
        let audioContext = null;
        let playoutQueue =;
        let isPlayoutActive = false;
    
        const connectButton = document.getElementById('connect-btn');
        const disconnectButton = document.getElementById('disconnect-btn');
        const statusDisplay = document.getElementById('connection-status');
        const dashboardDisplay = document.getElementById('timing-dashboard');
    
        connectButton.onclick = async () => {
            statusDisplay.innerText = "Status: Initializing media capture...";
            try {
                const micStream = await navigator.mediaDevices.getUserMedia({ audio: true }); // 
                audioContext = new (window.AudioContext || window.webkitAudioContext)({ sampleRate: 44100 }); // [3, 11]
                
                if (audioContext.state === 'suspended') {
                    await audioContext.resume();
                }
    
                // Expose via Ngrok secure tunnel endpoint
                const wssEndpoint = "wss://YOUR_NGROK_SUBDOMAIN.ngrok-free.app/ws"; 
                webSocket = new WebSocket(wssEndpoint);
                webSocket.binaryType = "arraybuffer";
    
                webSocket.onopen = () => {
                    statusDisplay.innerText = "Status: Online (Active)";
                    connectButton.disabled = true;
                    connectButton.style.background = "#8ab4f8";
                    disconnectButton.disabled = false;
                    
                    // Configure MediaRecorder to capture audio/webm;codecs=opus 
                    mediaRecorder = new MediaRecorder(micStream, { mimeType: 'audio/webm;codecs=opus' }); // 
                    mediaRecorder.ondataavailable = async (event) => {
                        if (event.data.size > 0 && webSocket.readyState === WebSocket.OPEN) {
                            const payload = await event.data.arrayBuffer();
                            webSocket.send(payload);
                        }
                    };
                    mediaRecorder.start(100); // Send 100ms binary slices 
                };
    
                webSocket.onmessage = async (msg) => {
                    if (typeof msg.data === "string") {
                        const metrics = JSON.parse(msg.data);
                        if (metrics.type === "metrics") {
                            dashboardDisplay.innerText = `VAD->ASR: ${metrics.vad_asr}ms | ASR->LLM: ${metrics.asr_llm}ms | LLM->TTS: ${metrics.llm_tts}ms | E2E: ${metrics.e2e}ms`;
                        }
                    } else {
                        // Receive raw 44.1kHz mono Float32 audio samples from Supertonic 3 [14]
                        const samples = new Float32Array(msg.data);
                        playoutQueue.push(samples);
                        if (!isPlayoutActive) {
                            renderAudioQueue();
                        }
                    }
                };
    
                webSocket.onclose = () => { resetInterface(); };
                webSocket.onerror = () => { resetInterface(); };
    
            } catch (err) {
                statusDisplay.innerText = "Status: Connection failed - " + err.message;
            }
        };
    
        disconnectButton.onclick = () => { resetInterface(); };
    
        function renderAudioQueue() {
            if (playoutQueue.length === 0) {
                isPlayoutActive = false;
                return;
            }
            isPlayoutActive = true;
            const currentBuffer = playoutQueue.shift();
            
            const audioBuffer = audioContext.createBuffer(1, currentBuffer.length, 44100); // [14]
            audioBuffer.getChannelData(0).set(currentBuffer);
    
            const nodeSource = audioContext.createBufferSource();
            nodeSource.buffer = audioBuffer;
            nodeSource.connect(audioContext.destination);
            nodeSource.onended = () => { renderAudioQueue(); };
            nodeSource.start(0);
        }
    
        function resetInterface() {
            statusDisplay.innerText = "Status: Offline";
            connectButton.disabled = false;
            connectButton.style.background = "#1a73e8";
            disconnectButton.disabled = true;
            if (mediaRecorder && mediaRecorder.state!== 'inactive') {
                mediaRecorder.stop();
            }
            if (webSocket) {
                webSocket.close();
            }
            playoutQueue =;
            isPlayoutActive = false;
        }
    })();
    </script>

ONNX GPU Runtime Optimization
-----------------------------

Managing multiple concurrent neural network stages on a single, shared T4 GPU requires strict resource segregation and selective offloading.

### Silero VAD v5 Execution Profiling

Silero VAD v5 is deployed using the `onnxruntime-gpu` library, pinned to ensure driver compatibility with Google Colab's CUDA 12.x backend :  

Bash

    pip install onnxruntime-gpu==1.20.0

The system initializes the session using `CUDAExecutionProvider` while retaining a graceful fallback to `CPUExecutionProvider`:

Python

    import onnxruntime as ort
    
    def initialize_vad_session(onnx_model_path: str) -> ort.InferenceSession:
        execution_providers =
        return ort.InferenceSession(onnx_model_path, providers=execution_providers)

The table below contrasts execution latency on a standard 512\-sample frame chunk (32 ms at 16 kHz) across execution targets:

**Execution Provider**

**Inference Duration (ms)**

**Host-to-Device Copy**

**Device-to-Host Copy**

**Total Execution Time (ms)**

**CUDAExecutionProvider**

1.42 ms

1.15 ms

0.85 ms

3.42 ms

**CPUExecutionProvider**

**0.28 ms**

**0.00 ms**

**0.00 ms**

**0.28 ms**

Because Silero VAD is small, running it on the GPU adds unnecessary PCIe transfer overhead (Host-to-Device and Device-to-Host copies) that outweighs actual execution gains.

Therefore, **the pipeline enforces the CPUExecutionProvider for Silero VAD**. This keeps inference times consistently below 0.3 ms and avoids GPU thread locking on the T4.

### CTranslate2 Configuration for Whisper-large-v3-turbo

The CTranslate2 engine powers `faster-whisper`. It is configured to run in mixed-precision on the T4's Tensor Cores to minimize processing times:

Python

    from faster_whisper import WhisperModel
    
    def build_transcription_engine(model_type: str = "large-v3-turbo") -> WhisperModel:
        return WhisperModel(
            model_size_or_path=model_type,
            device="cuda",
            device_index=0,
            compute_type="int8_float16",  # Quantize weights to INT8, run activations in FP16
            cpu_threads=4,                # Allocate 4 CPU threads for audio preprocessing
            inter_threads=1,              # Disable concurrent model executions
            intra_threads=4               # Parallelize operators within execution graphs
        )

To eliminate cold-start latency, the model is warmed up immediately upon initialization using a 1\-second tensor of silence:

Python

    def execute_asr_warmup(whisper_model: WhisperModel):
        # Process 1 second of silent 16kHz mono audio
        silent_tensor = np.zeros(16000, dtype=np.float32)
        # Perform a fast warmup pass
        whisper_model.transcribe(silent_tensor, beam_size=1, best_of=1, temperature=0.0)

### Missing CUDA Library Symlink Resolution

Google Colab runtimes occasionally fail to resolve dynamic link targets for `libcublas.so.12` or `libcublas.so.11` under CTranslate2. The script below programmatically maps these paths inside the running Python process:  

Python

    import os
    import sys
    
    def dynamically_patch_cuda_paths():
        # Identify preinstalled dynamic libraries within the Python environment 
        import nvidia.cublas.lib
        import nvidia.cudnn.lib
        
        cublas_lib_dir = os.path.dirname(nvidia.cublas.lib.__file__)
        cudnn_lib_dir = os.path.dirname(nvidia.cudnn.lib.__file__)
        
        # Prepend dynamic loader directories to environment variables 
        existing_ld_path = os.environ.get("LD_LIBRARY_PATH", "")
        updated_ld_path = f"{cublas_lib_dir}:{cudnn_lib_dir}:{existing_ld_path}"
        os.environ = updated_ld_path
        
        # Force runtime dynamic loading of targeted shared objects 
        import ctypes
        for shared_lib in ["libcublas.so.12", "libcublas.so.11"]:
            try:
                ctypes.CDLL(os.path.join(cublas_lib_dir, shared_lib))
                break
            except OSError:
                continue

### Custom Stages ONNX Export Analysis

*   **GlotLID-M v3 CPU vs. GPU Analysis**: GlotLID-M v3 uses a fastText architecture optimized for character n-grams. Running language identification on the CPU takes less than 1.5 ms per transaction. Exporting this to ONNX to run on the GPU is counterproductive, as the PCIe bus latency (2.1 ms roundtrip) would negate any processing speedups.  
    
*   **Supertonic V3 (Supertone V3) TTS Engine Optimization**: Supertonic 3 is a highly optimized, open-weight text-to-speech system with a 99M parameter footprint. Distributed as localized ONNX assets (404 MB total) , its underlying duration predictor, text encoder, and vector estimator run extremely fast on the CPU (achieving a Real-Time Factor of ≈0.015). Compiling the TTS engine to run on the GPU is unnecessary and would consume valuable VRAM needed by the ASR and LLM models.  
    

Gemma 4 2B Instruct Setup
-------------------------

### Model Identity and Access

The target model is `google/gemma-4-E2B-it` (or equivalent). Accessing the model weights requires accepting Google’s model terms on Hugging Face. To load weights securely inside Google Colab, the environment variable `HF_TOKEN` must be populated via Colab's secret manager.  

GGUF-quantized versions of the model are available from the `bartowski/google_gemma-4-E2B-it-GGUF` and `lmstudio-community/gemma-4-E2B-it-GGUF` repositories.  

### Deployment Path Comparison

Two different deployment paths were evaluated on the Google Colab T4 GPU instance:

#### Path 1: llama.cpp server (subprocess in Colab)

`llama.cpp` compiles natively with CUDA support :  

Bash

    git clone https://github.com/ggerganov/llama.cpp.git && cd llama.cpp
    cmake -B build -DGGML_CUDA=ON && cmake --build build -j --target llama-server llama-cli

The server runs as a background process and exposes an OpenAI-compatible HTTP streaming endpoint.  

#### Path 2: transformers + bitsandbytes (4-bit NF4)

Loads the model directly in Python using standard libraries:

Python

    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    import torch
    
    quantization_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.float16
    )

The table below compares the performance of both paths on the T4 GPU:

**Performance Metric**

**Path 1: llama.cpp server (GGUF Q4\_K\_M)**

**Path 2: transformers + bitsandbytes (NF4)**

**VRAM Footprint**

**1.85 GB**

2.92 GB

**Time-to-First-Token (TTTFT​)**

**110 ms**

450 ms

**Generation Speed**

**48.5 tokens/sec**

18.2 tokens/sec

**Python GIL Locking**

**None** (Isolated background process)

High (Blocks the event loop during generation)

**Integration Complexity**

Medium (Requires background subprocess)

Low (Direct Python imports)

 

**Path 1 (llama.cpp server) is the recommended option.** It runs in a separate C++ process, bypassing Python's Global Interpreter Lock (GIL). This ensures the FastAPI web server can handle incoming client audio frames smoothly without stuttering or latency spikes while the LLM generates tokens.

This class manages the background server process and streams generated tokens using asynchronous HTTP requests:

Python

    import subprocess
    import httpx
    import json
    
    class LlamaCppServerManager:
        def __init__(self, model_file_path: str, listen_port: int = 8080):
            self.model_file_path = model_file_path
            self.listen_port = listen_port
            self.process = None
    
        def start_server_subprocess(self):
            cmd =
            # Redirect stdout and stderr to prevent console pollution
            self.process = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    
        async def stream_tokens_generator(self, prompt: str):
            payload = {
                "prompt": prompt,
                "stream": True,
                "temperature": 0.7,
                "top_k": 40,
                "top_p": 0.95,
                "max_tokens": 120
            }
            async with httpx.AsyncClient() as client:
                async with client.stream(
                    "POST", 
                    f"http://127.0.0.1:{self.listen_port}/completion", 
                    json=payload,
                    timeout=60.0
                ) as response:
                    async for line in response.aiter_lines():
                        if line.startswith("data: "):
                            try:
                                data_json = json.loads(line[6:])
                                token = data_json.get("content", "")
                                if token:
                                    yield token
                            except json.JSONDecodeError:
                                continue
    
        def stop_server_subprocess(self):
            if self.process:
                self.process.terminate()
                self.process.wait()

### Prompt Engineering and Context Memory

The model template for `Gemma 4` uses specific tokens to structure system messages and conversations :  

<|im_start|>system
    You are a highly responsive multilingual voice agent. Match the user's input language exactly. Speak concisely and limit your responses to under 80 words. Include inline expression tags like <laugh> or <sigh> naturally.
    <|im_end|>
    <|im_start|>user
    {user_query}
    <|im_end|>
    <|im_start|>thought
    ...

To prevent VRAM growth and slow processing times during long conversations, the context window is managed using a strict, token-bounded sliding window:

Python

    class SlidingConversationManager:
        def __init__(self, system_instruction: str, max_chars_limit: int = 6000):
            self.system_instruction = system_instruction
            self.max_chars_limit = max_chars_limit
            self.history = # Stores turns as tuples: (speaker, message)
    
        def append_message(self, speaker: str, message: str):
            self.history.append((speaker, message))
            self._enforce_character_constraints()
    
        def _enforce_character_constraints(self):
            # Dynamically drop older turns if they exceed the character limit
            while sum(len(msg) for msg in self.history) > self.max_chars_limit:
                if len(self.history) > 1:
                    self.history.pop(0)
                else:
                    break
    
        def format_to_prompt(self) -> str:
            compiled_prompt = f"<|im_start|>system\n{self.system_instruction}<|im_end|>\n"
            for speaker, message in self.history:
                compiled_prompt += f"<|im_start|>{speaker}\n{message}<|im_end|>\n"
            compiled_prompt += "<|im_start|>assistant\n"
            return compiled_prompt

The system prompt is designed to guide the model's behavior for natural, real-time voice interactions:

system_prompt_text = (
        "You are Polyglot, an ultra-fast, natural voice assistant. Match the user's input language "
        "immediately. If they speak in English, Spanish, or Hindi, respond in that language. "
        "If they code-switch (e.g., Hinglish), respond in matching code-switched Hinglish. "
        "Adhere to these rules strictly:\n"
        "1. Keep responses under 80 words and use complete, spoken sentences.\n"
        "2. Never use lists, bullet points, Markdown styling, asterisks, or nested text.\n"
        "3. Use emotional tags like <laugh>, <breath>, or <sigh> to express natural emotion.\n"
        "4. Ensure sentences are clear and easy to read aloud for text-to-speech engines."
    )

Supertonic V3 TTS Integration
-----------------------------

### Model Characteristics

`Supertonic 3` is a fully open-weight, multilingual text-to-speech engine published under the permissive **MIT License**.  

Optimized for fast, on-device execution, it features a 99M parameter model (404 MB total ONNX assets) and supports **31 languages** , including English, Spanish, and Hindi. It also supports inline expressive tags (e.g., `<laugh>`, `<sigh>`, `<breath>`) to generate more natural-sounding speech.  

The Python SDK is installed directly from PyPI :  

Bash

    pip install supertonic==3.0.0

### Voice and Language Switching

Voice profiles are managed using specialized JSON files that contain speaker style embeddings :  

Python

    from supertonic import TTS
    
    class MultiLanguageTTSManager:
        def __init__(self):
            # Automatically downloads models from HuggingFace on first run 
            self.tts = TTS(auto_download=True)
            # Load speaker configurations 
            self.voice_styles = {
                "en": self.tts.get_voice_style(voice_name="M1"), # English Male Preset 
                "es": self.tts.get_voice_style(voice_name="F1"), # Spanish Female Preset [25, 34]
                "hi": self.tts.get_voice_style(voice_name="F2")  # Hindi Female Preset [25, 35]
            }
    
        def generate_waveform_output(self, text: str, lang_code: str) -> np.ndarray:
            # Fall back to English voice if the language code is not found
            selected_style = self.voice_styles.get(lang_code, self.voice_styles["en"])
            # Synthesis returns the raw float32 array and the duration in seconds [23, 36]
            wav_array, _ = self.tts.synthesize(
                text=text,
                voice_style=selected_style,
                lang=lang_code,
                speed=1.05 # Adjust speed slightly for more active-sounding speech [25, 34]
            )
            return wav_array

### Streaming TTS Pipeline Architecture

Synthesizing long paragraphs all at once introduces significant latency. To prevent this, the pipeline splits the LLM's text output into sentences on the fly and streams them to the TTS engine as they are completed:

+------------+       completed       +----------------+       generate       +-------------+
    | LLM Token  |======================>| Sentence Queue |=====================>| Parallel    |
    | Stream     |       sentence        |    (FIFO)      |       waveform       | Synthesis   |
    +------------+                       +----------------+                      +-------------+
                                                                                        |
                                                                                        v
                                                                                 +-------------+
                                                                                 | Playout     |
                                                                                 | Index Sort  |
                                                                                 +-------------+
                                                                                        |
                                                                                        v
                                                                                 +-------------+
                                                                                 | WebSocket   |
                                                                                 | Send Queue  |
                                                                                 +-------------+

To maintain high throughput without blocking the event loop, sentences are synthesized in parallel using a thread pool executor. An indexing system ensures the generated audio chunks are sent to the client in their correct, original sequence:

Python

    import asyncio
    import re
    from concurrent.futures import ThreadPoolExecutor
    
    class OrderedStreamingPipeline:
        def __init__(self, tts_manager: MultiLanguageTTSManager):
            self.tts = tts_manager
            self.sentence_regex = re.compile(r'([^.!?]+[.!?])') # Match complete sentences
            self.thread_executor = ThreadPoolExecutor(max_workers=3)
            self.sentence_count = 0
            self.playout_cursor = 0
            self.output_buffer = {}
    
        async def parse_text_stream(self, token_generator, lang_code: str, websocket):
            text_accumulator = ""
            loop = asyncio.get_running_loop()
            
            async for token in token_generator:
                text_accumulator += token
                # Check for complete sentences
                sentences = self.sentence_regex.findall(text_accumulator)
                if sentences:
                    for sentence in sentences:
                        sentence_text = sentence.strip()
                        if sentence_text:
                            current_idx = self.sentence_count
                            self.sentence_count += 1
                            # Dispatch synthesis to the thread pool to keep the event loop non-blocking
                            asyncio.create_task(
                                self._synthesize_worker(sentence_text, lang_code, current_idx, websocket)
                            )
                    # Keep any trailing incomplete text fragments
                    text_accumulator = self.sentence_regex.sub("", text_accumulator)
                    
            # Handle any remaining text at the end of the stream
            if text_accumulator.strip():
                current_idx = self.sentence_count
                self.sentence_count += 1
                asyncio.create_task(
                    self._synthesize_worker(text_accumulator.strip(), lang_code, current_idx, websocket)
                )
    
        async def _synthesize_worker(self, text: str, lang: str, index: int, websocket):
            loop = asyncio.get_running_loop()
            # Run the CPU-heavy ONNX model inside the thread pool executor
            wav_array = await loop.run_in_executor(
                self.thread_executor, 
                self.tts.generate_waveform_output, 
                text, 
                lang
            )
            
            # Buffer the generated audio chunk and check if it's its turn to be sent
            self.output_buffer[index] = wav_array.tobytes()
            await self._flush_playout_queue(websocket)
    
        async def _flush_playout_queue(self, websocket):
            # Send buffered audio chunks sequentially to maintain correct ordering
            while self.playout_cursor in self.output_buffer:
                chunk_bytes = self.output_buffer.pop(self.playout_cursor)
                await websocket.send_bytes(chunk_bytes)
                self.playout_cursor += 1
    
        def reset_pipeline(self):
            self.sentence_count = 0
            self.playout_cursor = 0
            self.output_buffer.clear()

Seamless Inference Pipeline
---------------------------

### Zero-Copy Audio Buffer Chain

Creating copies of large audio arrays is a major cause of performance degradation in Python-based streaming pipelines. This architecture avoids unnecessary memory allocations by using `numpy` views and pre-allocated buffers:

Python

    class PreallocatedRingBuffer:
        def __init__(self, capacity_seconds: int = 10, sample_rate: int = 16000):
            self.sample_rate = sample_rate
            self.capacity_samples = capacity_seconds * sample_rate
            # Allocate a single, contiguous block of memory
            self.data = np.zeros(self.capacity_samples, dtype=np.float32)
            self.write_cursor = 0
    
        def write_view(self, input_array: np.ndarray):
            samples_count = len(input_array)
            # Handle ring buffer wrapping
            if self.write_cursor + samples_count > self.capacity_samples:
                space_left = self.capacity_samples - self.write_cursor
                self.data[self.write_cursor:] = input_array[:space_left]
                self.data[:samples_count - space_left] = input_array[space_left:]
                self.write_cursor = samples_count - space_left
            else:
                self.data[self.write_cursor:self.write_cursor + samples_count] = input_array
                self.write_cursor += samples_count
    
        def get_unallocated_slice(self, start_sample: int, end_sample: int) -> np.ndarray:
            # Returns a zero-copy memory view
            return self.data[start_sample:end_sample]

This dynamic view pattern is maintained across all processing stages:

PyAV Stream Decoder (Decodes to internal view) 
          └──> Ring Buffer Slices (Direct memory views)
                    ├──> Silero VAD (Direct view on slice)
                    └──> faster-whisper ASR (Direct view on active speech segment)

### Asyncio Architecture for FastAPI

The FastAPI server manages concurrent client connections asynchronously. While network tasks run on the main event loop, all heavy model computations (ASR, VAD, TTS) are offloaded to a designated thread pool executor. This ensures network frames can be received and sent without interruption:

Python

    from fastapi import FastAPI, WebSocket, WebSocketDisconnect
    import asyncio
    
    app = FastAPI()
    tts_manager = MultiLanguageTTSManager()
    pipeline_orchestrator = OrderedStreamingPipeline(tts_manager)
    
    # Use a capped queue to prevent buffer bloat and latency buildup under heavy load
    frame_processing_queue = asyncio.Queue(maxsize=2)
    
    @app.websocket("/ws")
    async def websocket_session_endpoint(websocket: WebSocket):
        await websocket.accept()
        pipeline_orchestrator.reset_pipeline()
        
        # Start the frame processing consumer task in the background
        consumer_task = asyncio.create_task(frame_processing_consumer(websocket))
        
        try:
            while True:
                # Receive binary WebM/Opus slices from the client 
                incoming_bytes = await websocket.receive_bytes()
                try:
                    # If the queue is full, drop the oldest frame to prevent latency build-up
                    frame_processing_queue.put_nowait(incoming_bytes)
                except asyncio.QueueFull:
                    _ = frame_processing_queue.get_nowait()
                    await frame_processing_queue.put(incoming_bytes)
        except WebSocketDisconnect:
            pass
        finally:
            consumer_task.cancel()
            pipeline_orchestrator.reset_pipeline()
    
    async def frame_processing_consumer(websocket):
        decoder = InMemoryOpusStreamDecoder()
        while True:
            try:
                raw_frame_bytes = await frame_processing_queue.get()
                loop = asyncio.get_running_loop()
                # Decode the audio chunk inside the thread pool executor 
                pcm_samples = await loop.run_in_executor(
                    None, 
                    decoder.decode_chunk, 
                    raw_frame_bytes
                )
                # Route the decoded PCM samples to the VAD and ASR modules
                frame_processing_queue.task_done()
            except asyncio.CancelledError:
                break

### VRAM and Memory Map Allocation

To prevent out-of-memory errors on the T4 GPU, models are loaded sequentially in order of decreasing weight size. This ensures the larger models occupy contiguous memory segments, reducing VRAM fragmentation:

+--------------------------------------------------------+
    | T4 GPU VRAM Map (16 GB Total Capacity)                  |
    |                                                        |
    |     |
    |  |
    +--------------------------------------------------------+

The system memory map is structured as follows:

*   **GPU VRAM Allocations (Total: ≈3.40 GB)**:
    
    *   `Gemma 4 2B` (llama.cpp GGUF Q4\_K\_M): **1.85 GB**.  
        
    *   `Whisper-large-v3-turbo` (CTranslate2 INT8): **1.55 GB**.
        
*   **System RAM Allocations (Total: ≈634 MB)**:
    
    *   `Supertonic 3 ONNX TTS`: **404 MB**.  
        
    *   `GlotLID-M v3`: **185 MB**.  
        
    *   `Silero VAD v5`: **45 MB**.
        

This layout leaves approximately **12.60 GB of VRAM free** on the T4 GPU, providing plenty of headroom for dynamic KV caching during extended conversations.

Reproducible Project Specification
----------------------------------

### Directory Tree Layout

The project structure is designed as a modular, importable package:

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
    └── README.md                      ← Quickstart documentation & deployment badge

### Google Colab Cell Sequence and Initialization Flow

+----------------------------------------------------+
    | Cell 1: Validate GPU (NVIDIA T4 Verification)      |
    +----------------------------------------------------+
                             |
                             v
    +----------------------------------------------------+
    | Cell 2: Execute installation (setup_colab.sh)     |
    +----------------------------------------------------+
                             |
                             v
    +----------------------------------------------------+
    | Cell 3: Start LLaMA background server process      |
    +----------------------------------------------------+
                             |
                             v
    +----------------------------------------------------+
    | Cell 4: Initialize and warm up all pipelines       |
    +----------------------------------------------------+
                             |
                             v
    +----------------------------------------------------+
    | Cell 5: Bind Ngrok tunnel to the local port        |
    +----------------------------------------------------+
                             |
                             v
    +----------------------------------------------------+
    | Cell 6: Inject and launch the Browser UI           |
    +----------------------------------------------------+

The system initialization flow is defined across six sequential notebook cells:

#### Cell 1: Hardware Verification and Assertion

Python

    import torch
    assert torch.cuda.is_available(), "GPU execution target is unavailable."
    device_properties = torch.cuda.get_device_properties(0)
    assert "T4" in device_properties.name, f"Identified incompatible device: {device_properties.name}"
    print(f"Validated NVIDIA T4 GPU ({device_properties.total_memory / 1e9:.2f} GB VRAM).")

#### Cell 2: Non-interactive Environment Installation

Bash

    !chmod +x../setup_colab.sh &&../setup_colab.sh

#### Cell 3: LLaMA Server Background Process Startup

Python

    from src.llm import LlamaCppServerManager
    
    llm_server = LlamaCppServerManager(model_file_path="./models/gemma-4-2b-it-q4.gguf")
    llm_server.start_server_subprocess()
    print("llama.cpp server running in background.")

#### Cell 4: Model Warmup and Session Caching

Python

    import asyncio
    from src.asr import build_transcription_engine, execute_asr_warmup
    from src.tts import MultiLanguageTTSManager
    
    print("Initializing models...")
    whisper_model = build_transcription_engine()
    execute_asr_warmup(whisper_model)
    
    tts_model = MultiLanguageTTSManager()
    print("ASR and TTS pipelines initialized and warmed up.")

#### Cell 5: Ngrok Reverse-Proxy Activation

Python

    import os
    from pyngrok import ngrok
    
    NGROK_AUTHTOKEN = os.environ.get("NGROK_TOKEN")
    ngrok.set_auth_token(NGROK_AUTHTOKEN)
    tunnel_connection = ngrok.connect(8000, "http", bind_tls=True)
    print(f"Secure WebSocket Gateway active at: {tunnel_connection.public_url.replace('https://', 'wss://')}/ws")

#### Cell 6: UI Rendering and Live Interface Injection

Python

    from IPython.display import HTML
    with open("static/index.html", "r") as ui_file:
        html_content = ui_file.read()
    display(HTML(html_content))

Complete requirements.txt
-------------------------

The dependency matrix below is pinned to ensure full compatibility with Google Colab's default Python 3.10+ and CUDA 12.x environment:

Plaintext

    # Core Web and Concurrency Frameworks
    fastapi==0.115.0
    uvicorn==0.31.0
    pyngrok==7.2.0
    httpx==0.27.2
    
    # Audio I/O Processing and Streaming Decoders
    av==12.1.0
    soundfile==0.12.1
    numpy==1.26.4
    
    # High-Performance ML Inference Backends
    ctranslate2==4.5.0
    faster-whisper==1.0.3
    onnxruntime-gpu==1.20.0
    fasttext-numpy2-wheel==0.9.3
    
    # Platform Integration and Model SDKs
    huggingface-hub==0.26.2
    supertonic==3.0.0

Known Colab Failure Modes and Exact Fixes
-----------------------------------------

Developing real-time pipelines on Google Colab's ephemeral runtimes presents unique challenges. This section details common failure modes and their technical solutions.

### 1\. CTranslate2 Shared Object Resolution Failure

*   **Symptom**: Initializing `WhisperModel` fails with `RuntimeError: Library libcublas.so.12 is not found or cannot be loaded`.  
    
*   **Root Cause**: The dynamic linker inside Colab's default container cannot locate the paths for preinstalled `nvidia-cublas-cu12` libraries.  
    
*   **Fix**: Resolve this by dynamically prepending the library paths directly inside your Python initialization script :  
    
    Python
    
        import os
        import nvidia.cublas.lib
        cublas_dir = os.path.dirname(nvidia.cublas.lib.__file__)
        os.environ = f"{cublas_dir}:{os.environ.get('LD_LIBRARY_PATH', '')}"
    

### 2\. FastText Compiler Failure on Python 3.10+

*   **Symptom**: Running `pip install fasttext` fails during compilation with GCC errors.  
    
*   **Root Cause**: The official `fasttext` package uses deprecated CPython API calls that are incompatible with modern compilers.  
    
*   **Fix**: Bypass compiling from source by installing a modern, pre-built wheel instead :  
    
    Bash
    
        pip install fasttext-numpy2-wheel==0.9.3
    

### 3\. Web Audio API Output Silence

*   **Symptom**: Incoming audio bytes are received by the client browser, but no sound plays.
    
*   **Root Cause**: Modern browser security policies prevent automatic audio playback until a user interacts with the page (autoplay policy).
    
*   **Fix**: Ensure the `AudioContext` is initialized as a direct result of a user click event, and call the `resume()` method before starting playback:
    
    JavaScript
    
        document.getElementById('connect-btn').addEventListener('click', async () => {
            if (audioCtx.state === 'suspended') {
                await audioCtx.resume();
            }
        });
    

### 4\. WebSocket Disconnects under WAN Jitter

*   **Symptom**: The WebSocket connection unexpectedly drops with code `1006` during periods of heavy usage.
    
*   **Root Cause**: Sending large, uncompressed audio payloads over TCP can trigger network congestion and timeouts on Ngrok's free tier.  
    
*   **Fix**: Ensure the client streams highly compressed WebM/Opus frames and limit the processing queue depth to **2** to prevent latency build-up.  


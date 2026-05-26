import io
import re
import av
import numpy as np
import asyncio
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from src.vad import SpeechStateController
from src.asr import build_transcription_engine, execute_asr_warmup, transcribe_audio
from src.llm import LlamaCppServerManager, SlidingConversationManager, SYSTEM_PROMPT
from src.tts import MultiLanguageTTSManager, OrderedStreamingPipeline
from src.lang_id import LanguageIdentifier
from src.metrics import PipelineProfiler

app = FastAPI(title="Polyglot Real-Time Voice Agent")

# Enable CORS for local/external web interface access
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Route to serve the HTML web interface
app.mount("/static", StaticFiles(directory="static"), name="static")

@app.get("/")
async def get_index():
    from fastapi.responses import FileResponse
    return FileResponse("static/index.html")

# Shared singletons across connections (lazy initialized)
tts_manager = None
pipeline_orchestrator = None
whisper_model = None
lang_identifier = None
llm_server = None

# Frame processing queue to prevent buffer bloat
frame_processing_queue = asyncio.Queue(maxsize=2)

class InMemoryOpusStreamDecoder:
    """
    Decodes sequential WebM/Opus chunks in memory using PyAV.
    Resamples output to 16kHz Float32 mono on the fly.
    """
    def __init__(self, target_sample_rate: int = 16000):
        self.target_sample_rate = target_sample_rate
        self.buffer = io.BytesIO()
        self.container = None
        self.stream = None
        self.resampler = None
        self.bytes_read = 0

    def decode_chunk(self, input_bytes: bytes) -> np.ndarray:
        # Append incoming bytes to buffer
        self.buffer.write(input_bytes)
        self.buffer.seek(self.bytes_read)
        
        if self.container is None:
            try:
                self.container = av.open(self.buffer, mode='r')
                self.stream = self.container.streams.audio[0]
                self.resampler = av.AudioResampler(
                    format='fltp', # float32 planar output
                    layout='mono', 
                    rate=self.target_sample_rate
                )
            except Exception:
                # Buffer has insufficient bytes to initialize container structure
                return np.empty(0, dtype=np.float32)

        pcm_segments = []
        try:
            # Demux and decode packets starting from last read position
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


class PreallocatedRingBuffer:
    """
    Zero-copy ring buffer using pre-allocated contiguous memory views.
    """
    def __init__(self, capacity_seconds: int = 10, sample_rate: int = 16000):
        self.sample_rate = sample_rate
        self.capacity_samples = capacity_seconds * sample_rate
        self.data = np.zeros(self.capacity_samples, dtype=np.float32)
        self.write_cursor = 0

    def write_view(self, input_array: np.ndarray):
        samples_count = len(input_array)
        if self.write_cursor + samples_count > self.capacity_samples:
            space_left = self.capacity_samples - self.write_cursor
            self.data[self.write_cursor:] = input_array[:space_left]
            self.data[:samples_count - space_left] = input_array[space_left:]
            self.write_cursor = samples_count - space_left
        else:
            self.data[self.write_cursor:self.write_cursor + samples_count] = input_array
            self.write_cursor += samples_count

    def get_unallocated_slice(self, start_sample: int, end_sample: int) -> np.ndarray:
        return self.data[start_sample:end_sample]


@app.on_event("startup")
async def startup_event():
    global tts_manager, pipeline_orchestrator, whisper_model, lang_identifier, llm_server
    print("=== Initializing Models during Startup ===")
    
    # Initialize ASR
    whisper_model = build_transcription_engine()
    execute_asr_warmup(whisper_model)
    
    # Initialize TTS
    tts_manager = MultiLanguageTTSManager()
    pipeline_orchestrator = OrderedStreamingPipeline(tts_manager)
    
    # Initialize LID & LLM
    lang_identifier = LanguageIdentifier()
    llm_server = LlamaCppServerManager(model_file_path="models/gemma-4-2b-it-q4.gguf")
    llm_server.start_server_subprocess()
    
    # Wait until llama.cpp is fully loaded
    await llm_server.wait_until_ready(timeout_seconds=45)
    print("=== All Models Loaded and Ready ===")


@app.on_event("shutdown")
async def shutdown_event():
    global llm_server
    if llm_server:
        llm_server.stop_server_subprocess()


@app.websocket("/ws")
async def websocket_session_endpoint(websocket: WebSocket):
    await websocket.accept()
    print("WebSocket client connected.")
    
    pipeline_orchestrator.reset_pipeline()
    
    # Setup state handlers for this session
    speech_controller = SpeechStateController()
    conversation_manager = SlidingConversationManager(system_instruction=SYSTEM_PROMPT)
    profiler = PipelineProfiler()
    
    # Clear processing queue
    while not frame_processing_queue.empty():
        try:
            frame_processing_queue.get_nowait()
        except asyncio.QueueEmpty:
            break
            
    # Start the frame processing consumer task in the background
    consumer_task = asyncio.create_task(
        frame_processing_consumer(websocket, speech_controller, conversation_manager, profiler)
    )
    
    try:
        while True:
            # Receive binary WebM/Opus slices from client browser (100ms chunks)
            incoming_bytes = await websocket.receive_bytes()
            try:
                # If the queue is full, drop the oldest frame to prevent latency build-up
                frame_processing_queue.put_nowait(incoming_bytes)
            except asyncio.QueueFull:
                try:
                    _ = frame_processing_queue.get_nowait()
                except asyncio.QueueEmpty:
                    pass
                await frame_processing_queue.put(incoming_bytes)
    except WebSocketDisconnect:
        print("WebSocket client disconnected.")
    except Exception as e:
        print(f"Error in websocket loop: {e}")
    finally:
        consumer_task.cancel()
        pipeline_orchestrator.reset_pipeline()


async def frame_processing_consumer(websocket, speech_controller, conversation_manager, profiler):
    """
    Decodes audio chunks in executor and routes them to SpeechStateController (VAD).
    Triggers ASR -> LLM -> TTS on speech end.
    """
    decoder = InMemoryOpusStreamDecoder()
    loop = asyncio.get_running_loop()
    
    while True:
        try:
            raw_frame_bytes = await frame_processing_queue.get()
            
            # Decode audio chunk inside thread pool executor
            pcm_samples = await loop.run_in_executor(
                None, 
                decoder.decode_chunk, 
                raw_frame_bytes
            )
            
            if pcm_samples.size > 0:
                # Run VAD logic
                event, result_audio = speech_controller.feed_audio(pcm_samples)
                
                if event == "speech_start":
                    print("🎙️ Speech detected (user started speaking)...")
                    # Barge-in: immediately cancel assistant playout and reset TTS queue
                    pipeline_orchestrator.reset_pipeline()
                    
                elif event == "speech_end" and result_audio is not None:
                    print(f"🤫 End of speech detected. Audio size: {len(result_audio)} samples. Processing ASR...")
                    profiler.mark_speech_end()
                    
                    # Run ASR model in thread executor
                    text, detected_lang = await loop.run_in_executor(
                        None,
                        transcribe_audio,
                        whisper_model,
                        result_audio
                    )
                    profiler.mark_asr_done()
                    print(f"ASR Transcript: '{text}' [ASR Detected Lang: {detected_lang}]")
                    
                    if text.strip():
                        # Refine using fasttext fallback if active
                        lang = lang_identifier.identify_language(text, detected_lang)
                        print(f"Final Routed Language: {lang}")
                        
                        # Save user utterance and format ChatML prompt
                        conversation_manager.append_message("user", text)
                        prompt = conversation_manager.format_to_prompt()
                        
                        # Send user transcript message to the websocket client
                        await websocket.send_json({"type": "transcript", "sender": "user", "text": text})
                        
                        # Reset pipeline and bind profiler to OrderedStreamingPipeline
                        pipeline_orchestrator.reset_pipeline()
                        pipeline_orchestrator.profiler = profiler
                        
                        # Fetch token generator
                        token_generator = llm_server.stream_tokens_generator(prompt)
                        
                        # Wrapper to intercept first LLM token timestamp
                        async def intercept_first_token(tokens):
                            first = True
                            full_response = ""
                            async for token in tokens:
                                if first:
                                    profiler.mark_llm_first_token()
                                    first = False
                                full_response += token
                                yield token
                            conversation_manager.append_message("assistant", full_response)
                            # Send agent transcript message to the websocket client
                            await websocket.send_json({"type": "transcript", "sender": "agent", "text": full_response})
                            print(f"Agent Response: '{full_response}'")
                            
                        # Run parallel TTS synthesis
                        asyncio.create_task(
                            pipeline_orchestrator.parse_text_stream(
                                intercept_first_token(token_generator),
                                lang,
                                websocket
                            )
                        )
                    else:
                        print("ASR returned empty text. Skipping generation.")
                        
            frame_processing_queue.task_done()
            
        except asyncio.CancelledError:
            break
        except Exception as e:
            print(f"Error in frame_processing_consumer: {e}")
            try:
                frame_processing_queue.task_done()
            except ValueError:
                pass

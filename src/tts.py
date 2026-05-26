import re
import asyncio
import numpy as np
from concurrent.futures import ThreadPoolExecutor

try:
    from supertonic import TTS
    HAS_SUPERTONIC = True
except ImportError:
    HAS_SUPERTONIC = False
    print("⚠️ supertonic is not installed. TTS will operate in fallback mock mode.")

class MultiLanguageTTSManager:
    """
    Manages voice styles and generates Float32 WAV arrays using Supertonic v3.
    """
    def __init__(self, use_mock: bool = False):
        self.use_mock = use_mock or not HAS_SUPERTONIC
        self.sample_rate = 44100  # Outputs 44.1kHz mono PCM to browser
        
        if not self.use_mock:
            try:
                # Automatically downloads models from HuggingFace on first run
                self.tts = TTS(auto_download=True)
                # Load speaker configurations for target languages
                self.voice_styles = {
                    "en": self.tts.get_voice_style(voice_name="M1"), # English Male Preset
                    "es": self.tts.get_voice_style(voice_name="F1"), # Spanish Female Preset
                    "hi": self.tts.get_voice_style(voice_name="F2")  # Hindi Female Preset
                }
                print("✅ Supertonic TTS initialized successfully.")
            except Exception as e:
                print(f"⚠️ Failed to initialize native Supertonic TTS: {e}. Falling back to mock TTS.")
                self.use_mock = True

    def generate_waveform_output(self, text: str, lang_code: str) -> np.ndarray:
        """
        Synthesizes text into a 44.1kHz Float32 mono PCM numpy array.
        """
        if self.use_mock:
            # Generate mock tone/speech-like sound: duration proportional to text length
            # Average speech rate is ~15 characters per second
            duration = max(0.5, len(text) / 15.0)
            num_samples = int(self.sample_rate * duration)
            t = np.linspace(0, duration, num_samples, endpoint=False)
            # Create a simple modulation of a base frequency to simulate speech envelope
            freq = 150.0 if lang_code == "en" else (220.0 if lang_code == "es" else 180.0)
            envelope = 0.3 * np.sin(2 * np.pi * 3.0 * t) + 0.3
            waveform = envelope * np.sin(2 * np.pi * freq * t)
            return waveform.astype(np.float32)

        # Fall back to English style if language is not supported
        selected_style = self.voice_styles.get(lang_code, self.voice_styles["en"])
        
        # Clean emotional tags from text if needed, or let Supertonic handle them
        # synthesize returns (wav_array, duration)
        wav_array, _ = self.tts.synthesize(
            text=text,
            voice_style=selected_style,
            lang=lang_code,
            speed=1.05 # Adjust speed slightly for more active-sounding speech
        )
        return wav_array.astype(np.float32)


class OrderedStreamingPipeline:
    """
    Parses LLM text stream tokens, aggregates them into full sentences,
    synthesizes them in parallel, and flushes audio bytes sequentially
    via the active WebSocket connection.
    """
    def __init__(self, tts_manager: MultiLanguageTTSManager):
        self.tts = tts_manager
        # Match complete sentences (ending in ., !, ?, or corresponding Hindi/Spanish punctuation)
        self.sentence_regex = re.compile(r'([^.!?|।\n]+[.!?|।\n])')
        self.thread_executor = ThreadPoolExecutor(max_workers=3)
        self.sentence_count = 0
        self.playout_cursor = 0
        self.output_buffer = {}

    async def parse_text_stream(self, token_generator, lang_code: str, websocket):
        text_accumulator = ""
        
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
        # Run CPU-heavy TTS ONNX model in thread executor
        wav_array = await loop.run_in_executor(
            self.thread_executor, 
            self.tts.generate_waveform_output, 
            text, 
            lang
        )
        
        # Buffer the generated audio bytes
        self.output_buffer[index] = wav_array.tobytes()
        # Flush output buffer sequentially to the client
        await self._flush_playout_queue(websocket)

    async def _flush_playout_queue(self, websocket):
        # Send buffered audio chunks sequentially to maintain correct ordering
        while self.playout_cursor in self.output_buffer:
            chunk_bytes = self.output_buffer.pop(self.playout_cursor)
            try:
                # Send raw Float32 audio bytes directly to WebSocket
                await websocket.send_bytes(chunk_bytes)
            except Exception as e:
                print(f"Error sending audio bytes over WS: {e}")
                break
            self.playout_cursor += 1

    def reset_pipeline(self):
        self.sentence_count = 0
        self.playout_cursor = 0
        self.output_buffer.clear()

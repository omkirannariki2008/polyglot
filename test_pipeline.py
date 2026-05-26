import os
import wave
import struct
import numpy as np
import asyncio

from src.vad import SpeechStateController
from src.llm import SlidingConversationManager, SYSTEM_PROMPT
from src.tts import MultiLanguageTTSManager
from src.lang_id import LanguageIdentifier
from src.metrics import PipelineProfiler

def load_wav_file(filename) -> np.ndarray:
    """
    Loads a 16-bit PCM WAV file and returns a normalized float32 numpy array.
    """
    with wave.open(filename, 'rb') as w:
        params = w.getparams()
        nframes = params.nframes
        data = w.readframes(nframes)
        # Convert raw bytes to 16-bit integers
        samples = struct.unpack(f"<{nframes}h", data)
        # Normalize to [-1.0, 1.0] float32
        return np.array(samples, dtype=np.float32) / 32768.0

def test_conversation_manager():
    print("\n--- Testing SlidingConversationManager ---")
    mgr = SlidingConversationManager(system_instruction=SYSTEM_PROMPT, max_chars_limit=50)
    
    # Check system prompt
    prompt = mgr.format_to_prompt()
    assert SYSTEM_PROMPT in prompt
    print("✅ System prompt successfully configured.")
    
    # Append message and check sliding logic
    mgr.append_message("user", "Hello assistant, please reply to me in English.")
    mgr.append_message("assistant", "Sure, what's up?")
    mgr.append_message("user", "Can we discuss hotel booking options?")
    
    prompt = mgr.format_to_prompt()
    # Older message "Hello assistant..." should be popped to satisfy max_chars_limit (50 chars)
    assert "Hello assistant" not in prompt
    assert "Can we discuss" in prompt
    print("✅ Character constraint limit enforced correctly (sliding history works).")

def test_language_identifier():
    print("\n--- Testing LanguageIdentifier Fallbacks ---")
    lid = LanguageIdentifier()
    # Fasttext is likely missing in unit test, should fallback to ASR detected language
    lang1 = lid.identify_language("Hello, how are you?", fallback_lang="en")
    assert lang1 == "en"
    lang2 = lid.identify_language("Hola, ¿cómo estás?", fallback_lang="es")
    assert lang2 == "es"
    print("✅ Language identifier fallbacks work correctly.")

def test_tts_manager():
    print("\n--- Testing MultiLanguageTTSManager ---")
    # Force use of mock/fallback mode to avoid downloading large models during unit tests
    tts = MultiLanguageTTSManager(use_mock=True)
    
    # Synthesize in English
    wav_en = tts.generate_waveform_output("Hello, this is a test.", "en")
    assert isinstance(wav_en, np.ndarray)
    assert wav_en.dtype == np.float32
    assert tts.sample_rate == 44100
    print(f"✅ English synthesis generated {len(wav_en)} samples at 44.1kHz.")

    # Synthesize in Spanish
    wav_es = tts.generate_waveform_output("Hola, esta es una prueba.", "es")
    assert isinstance(wav_es, np.ndarray)
    assert wav_es.dtype == np.float32
    print(f"✅ Spanish synthesis generated {len(wav_es)} samples.")

def test_vad_speech_controller():
    print("\n--- Testing Silero VAD (v5 state) & SpeechStateController ---")
    wav_path = "datasets/scenario_1_en.wav"
    assert os.path.exists(wav_path), f"Test audio {wav_path} not found."
    
    audio_data = load_wav_file(wav_path)
    print(f"Loaded {wav_path}: {len(audio_data)} samples (~{len(audio_data)/16000:.2f} seconds)")
    
    # Initialize speech controller
    controller = SpeechStateController(
        speech_threshold=0.5, 
        silence_threshold=0.35,
        silence_duration_ms=300
    )
    
    # Mock VAD process_chunk to simulate speech starting and ending
    # Chunks are fed in 100ms intervals which contain ~3 VAD sub-chunks (each ~32ms).
    # Since SpeechStateController processes 512-sample chunks internally, 
    # we mock the sub-chunk count.
    sub_chunk_index = 0
    def mock_process_chunk(chunk):
        nonlocal sub_chunk_index
        sub_chunk_index += 1
        # Chunks 15 to 45 (approx 0.5s to 1.5s) represent active speech
        if 15 <= sub_chunk_index < 45:
            return 0.8 # high speech probability
        return 0.1 # silence
        
    controller.vad.process_chunk = mock_process_chunk
    
    # Feed audio in 100ms chunks (1600 samples at 16kHz)
    chunk_size = 1600
    cursor = 0
    events_triggered = []
    
    while cursor < len(audio_data):
        end = min(cursor + chunk_size, len(audio_data))
        chunk = audio_data[cursor:end]
        cursor = end
        
        event, result_audio = controller.feed_audio(chunk)
        if event is not None:
            events_triggered.append(event)
            print(f"VAD Event triggered: '{event}' at time {cursor/16000:.2f}s")
            if event == "speech_end" and result_audio is not None:
                print(f"  -> Extracted speech duration: {len(result_audio)/16000:.2f}s")
                assert len(result_audio) > 0
                
    print(f"VAD events detected: {events_triggered}")
    # Verify that we successfully transitioned to speech and back to silence
    assert "speech_start" in events_triggered
    assert "speech_end" in events_triggered
    print("✅ VAD State Controller ran successfully chunk-by-chunk.")

def main():
    print("==============================================")
    print("Starting Polyglot Pipeline Component Tests")
    print("==============================================")
    
    test_conversation_manager()
    test_language_identifier()
    test_tts_manager()
    test_vad_speech_controller()
    
    print("\n==============================================")
    print("🎉 All pipeline component tests passed successfully!")
    print("==============================================")

if __name__ == "__main__":
    main()

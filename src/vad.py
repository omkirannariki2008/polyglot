import os
import numpy as np
import onnxruntime as ort

class SileroVAD:
    """
    Inference wrapper for Silero VAD v5 ONNX model.
    Enforces CPUExecutionProvider to avoid GPU thread blocking and host-device copy overhead.
    """
    def __init__(self, model_path: str = "models/silero_vad.onnx", sample_rate: int = 16000):
        self.model_path = model_path
        self.sample_rate = sample_rate
        self.chunk_size = 512  # Silero v5 supports 512 samples (32ms) at 16kHz
        
        # Download dynamically if model file is missing
        if not os.path.exists(self.model_path):
            os.makedirs(os.path.dirname(self.model_path) or ".", exist_ok=True)
            print(f"Downloading Silero VAD v5 ONNX model to {self.model_path}...")
            import urllib.request
            url = "https://github.com/snakers4/silero-vad/raw/master/src/silero_vad/data/silero_vad.onnx"
            urllib.request.urlretrieve(url, self.model_path)
            
        # Initialize ONNX runtime session restricted to CPU
        self.session = ort.InferenceSession(self.model_path, providers=["CPUExecutionProvider"])
        self.reset()

    def reset(self):
        # Silero VAD v5 uses a single state tensor of shape [2, 1, 128]
        self._state = np.zeros((2, 1, 128), dtype=np.float32)

    def process_chunk(self, audio_chunk: np.ndarray) -> float:
        """
        Process a single 512-sample float32 chunk.
        Returns speech probability (float between 0.0 and 1.0).
        """
        # Ensure chunk is exactly 512 samples
        if len(audio_chunk) != self.chunk_size:
            if len(audio_chunk) < self.chunk_size:
                audio_chunk = np.pad(audio_chunk, (0, self.chunk_size - len(audio_chunk)))
            else:
                audio_chunk = audio_chunk[:self.chunk_size]
                
        # Prepare inputs
        audio_input = np.expand_dims(audio_chunk, axis=0) # [1, 512]
        
        ort_inputs = {
            "input": audio_input,
            "state": self._state,
            "sr": np.array(self.sample_rate, dtype=np.int64)
        }
        
        # Run inference
        ort_outs = self.session.run(None, ort_inputs)
        speech_prob = float(ort_outs[0][0, 0])
        self._state = ort_outs[1] # Update LSTM state
        
        return speech_prob


class SpeechStateController:
    """
    Maintains a state machine to track speech activation, buffering, 
    and end-of-speech silence detection.
    """
    def __init__(self, 
                 model_path: str = "models/silero_vad.onnx", 
                 speech_threshold: float = 0.5,
                 silence_threshold: float = 0.35,
                 silence_duration_ms: int = 500,
                 pre_speech_pad_ms: int = 300):
        
        self.vad = SileroVAD(model_path)
        self.speech_threshold = speech_threshold
        self.silence_threshold = silence_threshold
        
        self.sample_rate = 16000
        self.chunk_size = 512
        self.chunk_duration_ms = (self.chunk_size / self.sample_rate) * 1000  # ~32ms
        
        # Durations to counts
        self.max_silence_chunks = int(silence_duration_ms / self.chunk_duration_ms)
        self.pre_speech_chunks = int(pre_speech_pad_ms / self.chunk_duration_ms)
        
        # Buffers
        self.audio_accumulator = np.empty(0, dtype=np.float32)
        self.pre_speech_ring_buffer = []  # List of chunks
        self.speech_buffer = []           # List of chunks
        
        # State variables
        self.speech_active = False
        self.silence_chunk_count = 0
        
    def reset(self):
        self.vad.reset()
        self.audio_accumulator = np.empty(0, dtype=np.float32)
        self.pre_speech_ring_buffer.clear()
        self.speech_buffer.clear()
        self.speech_active = False
        self.silence_chunk_count = 0

    def feed_audio(self, audio_data: np.ndarray):
        """
        Feeds new PCM audio samples. Returns a tuple:
        (event_type, audio_to_process)
        event_type can be:
          - "speech_start": Speech just started
          - "speech_ongoing": Speech is active and buffered
          - "speech_end": User finished speaking (returns full speech segment)
          - None: Silence or buffering
        """
        # Append incoming audio to accumulator
        self.audio_accumulator = np.concatenate([self.audio_accumulator, audio_data])
        
        event = None
        result_audio = None
        
        # Process in 512-sample chunks
        while len(self.audio_accumulator) >= self.chunk_size:
            chunk = self.audio_accumulator[:self.chunk_size]
            self.audio_accumulator = self.audio_accumulator[self.chunk_size:]
            
            prob = self.vad.process_chunk(chunk)
            
            if not self.speech_active:
                if prob >= self.speech_threshold:
                    self.speech_active = True
                    self.silence_chunk_count = 0
                    event = "speech_start"
                    
                    # Consolidate pre-speech padding
                    self.speech_buffer = list(self.pre_speech_ring_buffer) + [chunk]
                    self.pre_speech_ring_buffer.clear()
                else:
                    # Maintain pre-speech padding buffer
                    self.pre_speech_ring_buffer.append(chunk)
                    if len(self.pre_speech_ring_buffer) > self.pre_speech_chunks:
                        self.pre_speech_ring_buffer.pop(0)
            else:
                self.speech_buffer.append(chunk)
                if prob < self.silence_threshold:
                    self.silence_chunk_count += 1
                    if self.silence_chunk_count >= self.max_silence_chunks:
                        # Speech has finished
                        event = "speech_end"
                        result_audio = np.concatenate(self.speech_buffer)
                        self.speech_active = False
                        self.speech_buffer.clear()
                        self.silence_chunk_count = 0
                        # Reset VAD state for next utterance
                        self.vad.reset()
                else:
                    self.silence_chunk_count = 0
                    event = "speech_ongoing"
                    
        return event, result_audio

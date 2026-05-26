import os
import ctypes
import numpy as np
from faster_whisper import WhisperModel

def dynamically_patch_cuda_paths():
    """
    Dynamically maps Colab/Linux CUDA paths for libcublas.so.12 / libcublas.so.11
    to solve CTranslate2 shared library loading failures.
    """
    try:
        import nvidia.cublas.lib
        import nvidia.cudnn.lib
        
        cublas_lib_dir = os.path.dirname(nvidia.cublas.lib.__file__)
        cudnn_lib_dir = os.path.dirname(nvidia.cudnn.lib.__file__)
        
        existing_ld_path = os.environ.get("LD_LIBRARY_PATH", "")
        # Correctly update LD_LIBRARY_PATH as a dictionary entry
        os.environ["LD_LIBRARY_PATH"] = f"{cublas_lib_dir}:{cudnn_lib_dir}:{existing_ld_path}"
        
        for shared_lib in ["libcublas.so.12", "libcublas.so.11"]:
            try:
                ctypes.CDLL(os.path.join(cublas_lib_dir, shared_lib))
                break
            except OSError:
                continue
        print("✅ CUDA paths patched successfully.")
    except Exception as e:
        print(f"⚠️ CUDA path patching skipped or failed: {e}")

# Run the patch dynamically upon import
dynamically_patch_cuda_paths()


def build_transcription_engine(model_type: str = "deepdml/faster-whisper-large-v3-turbo-ct2") -> WhisperModel:
    """
    Builds the faster-whisper transcription engine on GPU (cuda) with mixed precision,
    with a graceful CPU fallback for local testing.
    """
    # Detect if CUDA is available, else fallback to CPU
    import torch
    device = "cuda" if torch.cuda.is_available() else "cpu"
    compute_type = "int8_float16" if device == "cuda" else "int8"
    
    print(f"Initializing WhisperModel using device={device}, compute_type={compute_type}...")
    try:
        model = WhisperModel(
            model_size_or_path=model_type,
            device=device,
            device_index=0 if device == "cuda" else None,
            compute_type=compute_type,
            cpu_threads=4,
            inter_threads=1,
            intra_threads=4
        )
        print("✅ WhisperModel loaded successfully.")
        return model
    except Exception as e:
        print(f"⚠️ Failed to load model {model_type} on {device}: {e}")
        # Try a smaller model or fallback name
        fallback_model = "tiny"
        print(f"Retrying with fallback model '{fallback_model}' on CPU...")
        return WhisperModel(
            model_size_or_path=fallback_model,
            device="cpu",
            compute_type="int8"
        )


def execute_asr_warmup(whisper_model: WhisperModel):
    """
    Warms up the Whisper model with a 1-second silence tensor to eliminate cold-start latency.
    """
    print("Warming up ASR engine...")
    silent_tensor = np.zeros(16000, dtype=np.float32)
    # Fast transcription pass
    whisper_model.transcribe(silent_tensor, beam_size=1, best_of=1, temperature=0.0)
    print("✅ ASR engine warmed up.")


def transcribe_audio(whisper_model: WhisperModel, audio_data: np.ndarray) -> tuple:
    """
    Transcribes audio data (numpy float32 array, 16kHz mono).
    Returns a tuple (transcription_text, detected_language_code).
    """
    segments, info = whisper_model.transcribe(
        audio_data, 
        beam_size=1, 
        best_of=1, 
        temperature=0.0
    )
    
    # Consolidate segments
    text_list = [seg.text for seg in segments]
    full_text = " ".join(text_list).strip()
    
    return full_text, info.language

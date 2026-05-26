import time

class PipelineProfiler:
    """
    Measures latency across pipeline stages:
      - VAD to ASR (Transcription time)
      - ASR to LLM (Time to first token generation)
      - LLM to TTS (TTS synthesis startup)
      - End-to-End latency (End of speech to first synthesized audio output)
    """
    def __init__(self):
        self.t_speech_end = 0.0
        self.t_asr_done = 0.0
        self.t_llm_first_token = 0.0
        self.t_tts_first_audio = 0.0

    def mark_speech_end(self):
        self.t_speech_end = time.perf_counter()

    def mark_asr_done(self):
        self.t_asr_done = time.perf_counter()

    def mark_llm_first_token(self):
        self.t_llm_first_token = time.perf_counter()

    def mark_tts_first_audio(self):
        self.t_tts_first_audio = time.perf_counter()

    def get_metrics_dict(self) -> dict:
        """
        Calculates and returns relative latencies in milliseconds.
        """
        # Ensure all steps are recorded, fallback to default 0.0 if not
        t_speech_end = self.t_speech_end
        t_asr_done = self.t_asr_done if self.t_asr_done > 0 else t_speech_end
        t_llm_first_token = self.t_llm_first_token if self.t_llm_first_token > 0 else t_asr_done
        t_tts_first_audio = self.t_tts_first_audio if self.t_tts_first_audio > 0 else t_llm_first_token

        vad_asr = int((t_asr_done - t_speech_end) * 1000)
        asr_llm = int((t_llm_first_token - t_asr_done) * 1000)
        llm_tts = int((t_tts_first_audio - t_llm_first_token) * 1000)
        e2e = int((t_tts_first_audio - t_speech_end) * 1000)

        return {
            "type": "metrics",
            "vad_asr": max(0, vad_asr),
            "asr_llm": max(0, asr_llm),
            "llm_tts": max(0, llm_tts),
            "e2e": max(0, e2e)
        }

import os
import subprocess
import httpx
import json
import asyncio

class LlamaCppServerManager:
    """
    Manages the background llama-server process. 
    Bypasses the Python Global Interpreter Lock (GIL) by running in a separate C++ process.
    """
    def __init__(self, model_file_path: str, listen_port: int = 8080, bin_path: str = "/content/llama.cpp/build/bin/llama-server"):
        self.model_file_path = model_file_path
        self.listen_port = listen_port
        self.bin_path = bin_path
        self.process = None

    def start_server_subprocess(self):
        # Determine how to run. First try the mocked binary, then fallback to module mode, then fallback to standard command
        if os.path.exists(self.bin_path):
            cmd = [self.bin_path, "-m", self.model_file_path, "-c", "2048", "--port", str(self.listen_port), "-ngl", "99"]
            print(f"Starting llama-server using binary: {' '.join(cmd)}")
        else:
            # Fallback to direct llama_cpp python module server invocation if installed
            cmd = ["python3", "-m", "llama_cpp.server", "--model", self.model_file_path, "--port", str(self.listen_port), "--n_ctx", "2048"]
            print(f"Mock binary not found. Falling back to module execution: {' '.join(cmd)}")
            
        # Create models dir if not exists (so model_file_path can be downloaded/located)
        os.makedirs(os.path.dirname(self.model_file_path) or ".", exist_ok=True)
        
        # Start server background process
        # Redirect stdout and stderr to prevent console pollution
        self.process = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        
    async def wait_until_ready(self, timeout_seconds: int = 45):
        """
        Polls the server endpoint until it responds with 200 OK or hits the timeout.
        """
        url = f"http://127.0.0.1:{self.listen_port}/health"
        async with httpx.AsyncClient() as client:
            for i in range(timeout_seconds):
                try:
                    response = await client.get(url, timeout=1.0)
                    if response.status_code == 200:
                        print(f"✅ llama-server is ready on port {self.listen_port}!")
                        return True
                except Exception:
                    pass
                await asyncio.sleep(1.0)
        print(f"⚠️ llama-server readiness check timed out on port {self.listen_port}.")
        return False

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
            try:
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
            except Exception as e:
                print(f"Error communicating with LLM server: {e}")
                yield " [Error: LLM Server connection lost] "

    def stop_server_subprocess(self):
        if self.process:
            print("Stopping llama-server background process...")
            self.process.terminate()
            try:
                self.process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.process.kill()
            self.process = None
            print("✅ llama-server stopped.")


class SlidingConversationManager:
    """
    Manages token-bounded sliding window for chat context.
    Prevents memory overflow and slow processing times.
    """
    def __init__(self, system_instruction: str, max_chars_limit: int = 6000):
        self.system_instruction = system_instruction
        self.max_chars_limit = max_chars_limit
        self.history = [] # Stores turns as tuples: (speaker, message)

    def append_message(self, speaker: str, message: str):
        self.history.append((speaker, message))
        self._enforce_character_constraints()

    def _enforce_character_constraints(self):
        # Drop older turns if history characters exceed limit
        while sum(len(msg) for _, msg in self.history) > self.max_chars_limit:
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


# System prompt designed for rapid multilingual response and emotion mapping
SYSTEM_PROMPT = (
    "You are Polyglot, an ultra-fast, natural voice assistant. Match the user's input language "
    "immediately. If they speak in English, Spanish, or Hindi, respond in that language. "
    "If they code-switch (e.g., Hinglish), respond in matching code-switched Hinglish. "
    "Adhere to these rules strictly:\n"
    "1. Keep responses under 80 words and use complete, spoken sentences.\n"
    "2. Never use lists, bullet points, Markdown styling, asterisks, or nested text.\n"
    "3. Use emotional tags like <laugh>, <breath>, or <sigh> to express natural emotion.\n"
    "4. Ensure sentences are clear and easy to read aloud for text-to-speech engines."
)

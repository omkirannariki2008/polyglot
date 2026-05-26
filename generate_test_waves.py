import os
import wave
import struct
import math

def generate_mock_wav(filename, duration=3.0, frequency=220.0, sample_rate=16000):
    """
    Generates a 16kHz, 16-bit mono PCM WAV file with a simple modulated sine wave
    to simulate spoken audio envelope for VAD testing.
    """
    os.makedirs(os.path.dirname(filename) or ".", exist_ok=True)
    num_samples = int(duration * sample_rate)
    
    with wave.open(filename, 'wb') as w:
        w.setnchannels(1)
        w.setsampwidth(2) # 16-bit PCM
        w.setframerate(sample_rate)
        
        frames = []
        for i in range(num_samples):
            t = i / sample_rate
            # Create a simple envelope (simulating speech pauses/vocalizations)
            envelope = 0.5 * (math.sin(2 * math.pi * 1.5 * t) + 1.0)
            val = envelope * math.sin(2 * math.pi * frequency * t)
            
            # Bound and pack
            val_int = int(max(-32768, min(32767, val * 32767)))
            frames.append(struct.pack('<h', val_int))
            
        w.writeframes(b''.join(frames))
    print(f"Generated {filename} (duration: {duration}s, sample_rate: {sample_rate}Hz)")

if __name__ == "__main__":
    generate_mock_wav("datasets/scenario_1_en.wav", duration=4.0, frequency=220.0)
    generate_mock_wav("datasets/scenario_2_es.wav", duration=4.0, frequency=260.0)
    generate_mock_wav("datasets/scenario_4_code.wav", duration=5.0, frequency=300.0)

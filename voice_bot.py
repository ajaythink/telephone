import base64
import collections
import io
import json
import os
import queue
import numpy as np
import requests
import sounddevice as sd
from scipy.io import wavfile
from dotenv import load_dotenv
from google import genai
from google.genai import types

# 1. API Keys load karein
load_dotenv()
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
SARVAM_API_KEY = os.getenv("SARVAM_API_KEY")

if not GEMINI_API_KEY or not SARVAM_API_KEY:
    raise ValueError(".env file me GEMINI_API_KEY aur SARVAM_API_KEY dono check karein!")

# 2. Knowledge Base load karein
with open("knowledge_base.json", "r", encoding="utf-8") as f:
    knowledge_data = json.load(f)

# 3. Call Transfer Tool
def transfer_to_human(reason: str) -> str:
    """Jab caller ka sawal knowledge base me na ho ya wo insaan se baat karna chahe, tab is function ko call karein."""
    print(f"\n[SYSTEM ALERT: Call personal number par transfer ho rahi hai... Reason: {reason}]\n")
    return "Call successfully transferred to human operator."

# 4. Gemini Setup
system_instruction = f"""
Aap is sanstha ke ek vinamra (polite) aur helpful AI Voice Calling Agent hain.
Aapko niche diye gaye JSON data ke basis par hi jawab dena hai:

{json.dumps(knowledge_data, ensure_ascii=False, indent=2)}

Rules:
1. Hamesha natural Hindi (Devanagari script) me aur chhote (1 se 2) sentences me jawab dein, kyunki ise bolkar sunaya jayega.
2. Apni taraf se koi fees, timing ya jankari guess na karein.
3. Agar caller kuch aisa puche jo upar data me nahi hai, ya wo kisi insaan/sir se baat karna chahe, toh turant 'transfer_to_human' tool call karein aur caller ko bol dein ki call transfer ki ja rahi hai.
"""

client = genai.Client()
chat = client.chats.create(
    model="gemini-3.5-flash-lite",
    config=types.GenerateContentConfig(
        system_instruction=system_instruction,
        tools=[transfer_to_human],
        temperature=0.3,
    ),
)

# ==========================================
# VAD SETTINGS (Apne room ke hisaab se adjust karein)
# ==========================================
SAMPLE_RATE = 16000
CHUNK_DURATION = 0.1          # 100ms ka ek chunk
CHUNK_SIZE = int(SAMPLE_RATE * CHUNK_DURATION)
SILENCE_THRESHOLD = 500       # Awaaz ka level (agar pankhe ka shor zyada ho toh 800-1000 karein)
SILENCE_DURATION = 1.0        # Kitne second chup rehne par recording ruke
MIN_SPEECH_DURATION = 0.4     # Chhote click/khansi ko ignore karne ke liye


MAX_RECORD_DURATION = 10.0    # एक बार में अधिकतम 10 सेकंड रिकॉर्डिंग
# 5. Hands-Free Automatic Recording Function (VAD)
def record_audio_handsfree():
    q = queue.Queue()

    def callback(indata, frames, time, status):
        q.put(indata.copy())

    print("\n🎤 Sun raha hoon... (Seedha bolna shuru karein)")

    pre_buffer = collections.deque(maxlen=4)  # Bolne se pehle ka 0.4 sec audio save rakhega
    recorded_chunks = []
    speaking = False
    silent_chunks = 0
    speech_chunks = 0

    max_silent_chunks = int(SILENCE_DURATION / CHUNK_DURATION)
    min_speech_chunks = int(MIN_SPEECH_DURATION / CHUNK_DURATION)
    max_total_chunks = int(MAX_RECORD_DURATION / CHUNK_DURATION)

    with sd.InputStream(
        samplerate=SAMPLE_RATE,
        channels=1,
        dtype="int16",
        blocksize=CHUNK_SIZE,
        callback=callback,
    ):
        while True:
            chunk = q.get()
            # Chunk ka volume (RMS) calculate karein
            rms = np.sqrt(np.mean(chunk.astype(np.float32) ** 2))

            state = "SPEAKING" if speaking else "LISTENING"
            print(f"\rRMS: {int(rms):4d} | State: {state}   ", end="", flush=True)

            if not speaking:
                pre_buffer.append(chunk)
                if rms > SILENCE_THRESHOLD:
                    speaking = True
                    print("🗣️ Awaaz detect hui, record kar raha hoon...")
                    recorded_chunks.extend(list(pre_buffer))
                    speech_chunks = 1
                    silent_chunks = 0
            else:
                recorded_chunks.append(chunk)
                if rms > SILENCE_THRESHOLD:
                    silent_chunks = 0
                    speech_chunks += 1
                else:
                    silent_chunks += 1

                if len(recorded_chunks) >= max_total_chunks:
                    print("\n⏱️ Max time poora hua, ab process kar raha hoon...")
                    break

                # Agar user 1.0 second chup ho gaya
                if silent_chunks >= max_silent_chunks:
                    if speech_chunks >= min_speech_chunks:
                        print("\n✅ Recording ruki, ab process kar raha hoon...")
                        break
                    else:
                        # Bahut chhota shor tha (jaise click), reset karein
                        print("\n⚠️ Bahut chhoti awaaz thi, phir se sun raha hoon...")
                        speaking = False
                        recorded_chunks = []
                        silent_chunks = 0
                        speech_chunks = 0

    audio_data = np.concatenate(recorded_chunks, axis=0)
    wav_buffer = io.BytesIO()
    wavfile.write(wav_buffer, SAMPLE_RATE, audio_data)
    wav_buffer.seek(0)
    return wav_buffer

# 6. Sarvam AI: Speech-to-Text (STT)
def speech_to_text(wav_buffer):
    url = "https://api.sarvam.ai/speech-to-text"
    headers = {"api-subscription-key": SARVAM_API_KEY}
    files = {"file": ("audio.wav", wav_buffer, "audio/wav")}
    data = {"language_code": "hi-IN"}

    response = requests.post(url, headers=headers, files=files, data=data)
    if response.status_code != 200:
        print("STT Error:", response.text)
        return ""
    return response.json().get("transcript", "")

# 7. Sarvam AI: Text-to-Speech (TTS) aur Speaker par play karna
def text_to_speech_and_play(text):
    url = "https://api.sarvam.ai/text-to-speech"
    headers = {
        "api-subscription-key": SARVAM_API_KEY,
        "Content-Type": "application/json",
    }
    payload = {
        "inputs": [text],
        "target_language_code": "hi-IN",
        "speaker": "priya",
        "model": "bulbul:v3",
    }

    response = requests.post(url, headers=headers, json=payload)
    if response.status_code != 200:
        print("TTS Error:", response.text)
        return

    audio_base64 = response.json()["audios"][0]
    audio_bytes = base64.b64decode(audio_base64)
    sample_rate, audio_data = wavfile.read(io.BytesIO(audio_bytes))

    sd.play(audio_data, sample_rate)
    sd.wait()

# 8. Main Hands-Free Loop
print("==================================================")
print("AI Voice Agent (Hands-Free VAD Mode) taiyar hai!")
print("Band karne ke liye Ctrl + C dabayein.")
print("==================================================")

try:
    while True:
        wav_audio = record_audio_handsfree()
        print("⏳ Aapki awaaz samajh raha hoon...")

        user_text = speech_to_text(wav_audio)
        if not user_text.strip():
            print("Awaaz clear nahi aayi, dobara bolein.")
            continue

        print(f"Caller (You): {user_text}")

        # Gemini se jawab lein
        response = chat.send_message(user_text)
        ai_reply = response.text
        print(f"AI Agent: {ai_reply}")

        # Speaker par bolkar sunayein
        text_to_speech_and_play(ai_reply)

except KeyboardInterrupt:
    print("\nCall samapt hui.")

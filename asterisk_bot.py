import base64
import collections
import io
import json
import os
import queue
import socket
import struct
import threading
import time
import uuid
from math import gcd

import numpy as np
import requests
from dotenv import load_dotenv
from google import genai
from google.genai import types
from scipy.io import wavfile
from scipy.signal import resample_poly

# 1. Paths & Environment (.env aur knowledge_base.json usi folder se load honge)
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
load_dotenv(os.path.join(BASE_DIR, ".env"))

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
SARVAM_API_KEY = os.getenv("SARVAM_API_KEY")

if not GEMINI_API_KEY or not SARVAM_API_KEY:
    raise ValueError(".env file me GEMINI_API_KEY aur SARVAM_API_KEY dono check karein!")

AUDIOSOCKET_HOST = os.getenv("AUDIOSOCKET_HOST", "0.0.0.0")
AUDIOSOCKET_PORT = int(os.getenv("AUDIOSOCKET_PORT", "9090"))

# Asterisk AMI Settings (production/VPS par .env me override karein)
AMI_HOST = os.getenv("AMI_HOST", "127.0.0.1")
AMI_PORT = int(os.getenv("AMI_PORT", "5038"))
AMI_USERNAME = os.getenv("AMI_USERNAME", "aibot")
AMI_SECRET = os.getenv("AMI_SECRET", "AiBotAmiPass2026")
TRANSFER_CONTEXT = os.getenv("TRANSFER_CONTEXT", "local-test")
TRANSFER_EXTENSION = os.getenv("TRANSFER_EXTENSION", "1002")

# 2. Knowledge Base load karein
with open(os.path.join(BASE_DIR, "knowledge_base.json"), "r", encoding="utf-8") as f:
    knowledge_data = json.load(f)

# 3. Gemini Client & Base Prompt
system_instruction = f"""
Aap is sanstha ke ek vinamra (polite) aur helpful AI Voice Calling Agent hain.
Aapko niche diye gaye JSON data ke basis par hi jawab dena hai:

{json.dumps(knowledge_data, ensure_ascii=False, indent=2)}

Rules:
1. Hamesha natural Hindi (Devanagari script) me aur chhote (1 se 2) sentences me jawab dein, kyunki ise phone call par bolkar sunaya jayega.
2. Apni taraf se koi fees, timing ya jankari guess na karein.
3. Agar caller kuch aisa puche jo upar data me nahi hai, ya wo kisi insaan/sir se baat karna chahe, toh turant 'transfer_to_human' tool call karein aur caller ko bol dein ki call transfer ki ja rahi hai.
"""

client = genai.Client()

# 4. AudioSocket Protocol Constants (Asterisk slin: 8kHz, 16-bit LE, mono)
MSG_HANGUP = 0x00
MSG_UUID = 0x01
MSG_DTMF = 0x02
MSG_AUDIO = 0x10
MSG_ERROR = 0xFF

ASTERISK_SAMPLE_RATE = 8000
FRAME_DURATION = 0.020                                          # 20ms per packet
SAMPLES_PER_FRAME = int(ASTERISK_SAMPLE_RATE * FRAME_DURATION)  # 160 samples
BYTES_PER_FRAME = SAMPLES_PER_FRAME * 2                         # 320 bytes

# 5. Telephony VAD Settings (20ms frames ke hisaab se)
SILENCE_THRESHOLD = 500       # Background shor zyada ho to 700-1000 karein
SILENCE_DURATION = 1.0        # Kitne sec chup rehne par recording ruke
MIN_SPEECH_DURATION = 0.4     # Chhote click/khansi ko ignore kare
MAX_RECORD_DURATION = 10.0    # Max ek turn ki recording
GREETING_TEXT = "नमस्ते! मैं आपकी क्या सहायता कर सकती हूँ?"

PRE_BUFFER_FRAMES = 20                                         # 0.4s pre-buffer
MAX_SILENT_FRAMES = int(SILENCE_DURATION / FRAME_DURATION)     # 50 frames
MIN_SPEECH_FRAMES = int(MIN_SPEECH_DURATION / FRAME_DURATION)  # 20 frames
MAX_TOTAL_FRAMES = int(MAX_RECORD_DURATION / FRAME_DURATION)   # 500 frames


# ==========================================
# ASTERISK AMI TRANSFER HELPERS
# ==========================================
def _ami_recv_until(sock: socket.socket, delimiter: bytes, buffer: bytearray) -> bytes:
    while True:
        idx = buffer.find(delimiter)
        if idx != -1:
            end = idx + len(delimiter)
            data = bytes(buffer[:idx])
            del buffer[:end]
            return data
        chunk = sock.recv(4096)
        if not chunk:
            raise ConnectionError("AMI connection unexpectedly closed.")
        buffer.extend(chunk)


def _ami_parse_block(raw: bytes) -> dict:
    msg = {}
    for line in raw.decode("utf-8", errors="ignore").split("\r\n"):
        if ":" in line:
            key, value = line.split(":", 1)
            msg[key.strip()] = value.strip()
    return msg


def _ami_send_action(sock: socket.socket, fields: dict):
    payload = "".join(f"{k}: {v}\r\n" for k, v in fields.items()) + "\r\n"
    sock.sendall(payload.encode("utf-8"))


def transfer_call_via_ami(call_uuid: str, target_exten: str = TRANSFER_EXTENSION) -> bool:
    if not call_uuid:
        print("❌ AMI Transfer Error: Call UUID empty hai.")
        return False

    sock = None
    try:
        sock = socket.create_connection((AMI_HOST, AMI_PORT), timeout=5.0)
        sock.settimeout(5.0)
        buf = bytearray()
        deadline = time.monotonic() + 10.0

        # 1. Banner read karein
        _ami_recv_until(sock, b"\r\n", buf)

        # 2. AMI Login
        login_id = f"login-{uuid.uuid4().hex[:8]}"
        _ami_send_action(sock, {
            "Action": "Login",
            "ActionID": login_id,
            "Username": AMI_USERNAME,
            "Secret": AMI_SECRET,
        })
        while True:
            if time.monotonic() > deadline:
                raise TimeoutError("AMI Login timeout.")
            msg = _ami_parse_block(_ami_recv_until(sock, b"\r\n\r\n", buf))
            if msg.get("ActionID") == login_id and "Response" in msg:
                if msg.get("Response") != "Success":
                    raise RuntimeError(f"AMI Login failed: {msg.get('Message', msg)}")
                break

        # 3. Active AudioSocket channel dhoondhein (UUID match se)
        list_id = f"list-{uuid.uuid4().hex[:8]}"
        _ami_send_action(sock, {"Action": "CoreShowChannels", "ActionID": list_id})
        target_channel = None
        needle = call_uuid.strip().lower()

        while True:
            if time.monotonic() > deadline:
                raise TimeoutError("AMI CoreShowChannels timeout.")
            msg = _ami_parse_block(_ami_recv_until(sock, b"\r\n\r\n", buf))
            if msg.get("ActionID") != list_id:
                continue
            if msg.get("Response") == "Error":
                raise RuntimeError(f"CoreShowChannels error: {msg.get('Message', msg)}")
            event = msg.get("Event", "")
            if event == "CoreShowChannel":
                app_name = msg.get("Application", "").lower()
                app_data = msg.get("ApplicationData", "").lower()
                if app_name == "audiosocket" and needle in app_data:
                    target_channel = msg.get("Channel")
            elif event == "CoreShowChannelsComplete":
                break

        if not target_channel:
            print(f"❌ AMI Transfer Error: UUID {call_uuid} wala active channel nahi mila.")
            return False

        # 4. Call ko human extension (1002) par Redirect karein
        redirect_id = f"redir-{uuid.uuid4().hex[:8]}"
        print(f"🔀 AMI Redirect: {target_channel} -> {TRANSFER_CONTEXT},{target_exten},1")
        _ami_send_action(sock, {
            "Action": "Redirect",
            "ActionID": redirect_id,
            "Channel": target_channel,
            "Context": TRANSFER_CONTEXT,
            "Exten": target_exten,
            "Priority": "1",
        })
        while True:
            if time.monotonic() > deadline:
                raise TimeoutError("AMI Redirect timeout.")
            msg = _ami_parse_block(_ami_recv_until(sock, b"\r\n\r\n", buf))
            if msg.get("ActionID") == redirect_id and "Response" in msg:
                if msg.get("Response") != "Success":
                    raise RuntimeError(f"AMI Redirect failed: {msg.get('Message', msg)}")
                break

        print(f"✅ Call successfully redirected to extension {target_exten}!")
        return True

    except Exception as e:
        print(f"❌ AMI Transfer Exception: {e}")
        return False
    finally:
        if sock is not None:
            try:
                _ami_send_action(sock, {"Action": "Logoff"})
            except OSError:
                pass
            try:
                sock.close()
            except OSError:
                pass


# ==========================================
# AUDIO & API HELPERS
# ==========================================
def recv_exact(conn: socket.socket, n: int, hangup_event: threading.Event):
    buf = bytearray()
    while len(buf) < n:
        if hangup_event.is_set():
            return None
        try:
            chunk = conn.recv(n - len(buf))
        except socket.timeout:
            continue
        except OSError:
            return None
        if not chunk:
            return None
        buf.extend(chunk)
    return bytes(buf)


def send_packet(conn: socket.socket, send_lock: threading.Lock, msg_type: int, payload: bytes = b""):
    header = struct.pack(">BH", msg_type, len(payload))
    with send_lock:
        conn.sendall(header + payload)


def speech_to_text(wav_buffer: io.BytesIO) -> str:
    url = "https://api.sarvam.ai/speech-to-text"
    headers = {"api-subscription-key": SARVAM_API_KEY}
    files = {"file": ("audio.wav", wav_buffer, "audio/wav")}
    data = {"language_code": "hi-IN"}

    try:
        response = requests.post(url, headers=headers, files=files, data=data, timeout=20)
    except requests.RequestException as e:
        print(f"STT Network Error: {e}")
        return ""

    if response.status_code != 200:
        print("STT Error:", response.text)
        return ""
    return response.json().get("transcript", "")


def convert_wav_to_pcm8k(audio_bytes: bytes) -> bytes:
    sr, audio_data = wavfile.read(io.BytesIO(audio_bytes))

    if audio_data.dtype == np.uint8:
        samples = (audio_data.astype(np.float32) - 128.0) * 256.0
    elif np.issubdtype(audio_data.dtype, np.floating):
        samples = audio_data.astype(np.float32) * 32767.0
    elif audio_data.dtype == np.int32:
        samples = audio_data.astype(np.float32) / 65536.0
    else:
        samples = audio_data.astype(np.float32)

    if samples.ndim > 1:
        samples = samples.mean(axis=1)

    if int(sr) != ASTERISK_SAMPLE_RATE:
        g = gcd(int(sr), ASTERISK_SAMPLE_RATE)
        up = ASTERISK_SAMPLE_RATE // g
        down = int(sr) // g
        samples = resample_poly(samples, up, down)

    return np.clip(samples, -32768, 32767).astype("<i2").tobytes()


def text_to_speech_pcm(text: str) -> bytes:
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

    try:
        response = requests.post(url, headers=headers, json=payload, timeout=20)
    except requests.RequestException as e:
        print(f"TTS Network Error: {e}")
        return b""

    if response.status_code != 200:
        print("TTS Error:", response.text)
        return b""

    audio_base64 = response.json()["audios"][0]
    wav_bytes = base64.b64decode(audio_base64)
    return convert_wav_to_pcm8k(wav_bytes)


def stream_pcm_to_asterisk(
    conn: socket.socket,
    send_lock: threading.Lock,
    pcm_bytes: bytes,
    hangup_event: threading.Event,
    speaking_event: threading.Event,
):
    if not pcm_bytes or hangup_event.is_set():
        return

    speaking_event.set()
    try:
        next_tick = time.monotonic()
        for offset in range(0, len(pcm_bytes), BYTES_PER_FRAME):
            if hangup_event.is_set():
                break
            chunk = pcm_bytes[offset : offset + BYTES_PER_FRAME]
            if len(chunk) < BYTES_PER_FRAME:
                chunk += b"\x00" * (BYTES_PER_FRAME - len(chunk))
            send_packet(conn, send_lock, MSG_AUDIO, chunk)
            next_tick += FRAME_DURATION
            sleep_time = next_tick - time.monotonic()
            if sleep_time > 0:
                time.sleep(sleep_time)
        if not hangup_event.is_set():
            time.sleep(0.25)
    except OSError as e:
        print(f"Send Error: {e}")
        hangup_event.set()
    finally:
        speaking_event.clear()


def record_utterance_from_queue(audio_queue: queue.Queue, hangup_event: threading.Event):
    while True:
        try:
            audio_queue.get_nowait()
        except queue.Empty:
            break

    print("\n🎤 Caller ki awaaz sun raha hoon...")
    pre_buffer = collections.deque(maxlen=PRE_BUFFER_FRAMES)
    recorded_frames = []
    speaking = False
    silent_frames = 0
    speech_frames = 0

    while not hangup_event.is_set():
        try:
            frame = audio_queue.get(timeout=0.2)
        except queue.Empty:
            continue

        even_len = (len(frame) // 2) * 2
        if even_len == 0:
            continue
        frame = frame[:even_len]

        samples = np.frombuffer(frame, dtype="<i2")
        rms = float(np.sqrt(np.mean(samples.astype(np.float32) ** 2)))

        if not speaking:
            pre_buffer.append(frame)
            if rms > SILENCE_THRESHOLD:
                speaking = True
                print(f"🗣️ Awaaz detect hui (RMS: {int(rms)}), record kar raha hoon...")
                recorded_frames.extend(list(pre_buffer))
                speech_frames = 1
                silent_frames = 0
        else:
            recorded_frames.append(frame)
            if rms > SILENCE_THRESHOLD:
                silent_frames = 0
                speech_frames += 1
            else:
                silent_frames += 1

            if len(recorded_frames) >= MAX_TOTAL_FRAMES:
                print("⏱️ Max recording time poora hua, process kar raha hoon...")
                break

            if silent_frames >= MAX_SILENT_FRAMES:
                if speech_frames >= MIN_SPEECH_FRAMES:
                    print("✅ Recording ruki, process kar raha hoon...")
                    break
                else:
                    print("⚠️ Bahut chhoti awaaz thi, phir se sun raha hoon...")
                    speaking = False
                    recorded_frames = []
                    silent_frames = 0
                    speech_frames = 0

    if hangup_event.is_set() or not recorded_frames:
        return None

    pcm_data = np.frombuffer(b"".join(recorded_frames), dtype="<i2")
    wav_buffer = io.BytesIO()
    wavfile.write(wav_buffer, ASTERISK_SAMPLE_RATE, pcm_data)
    wav_buffer.seek(0)
    return wav_buffer


# ==========================================
# PER-CALL HANDLER
# ==========================================
def handle_call(conn: socket.socket, addr):
    print(f"\n📞 Nayi Asterisk call connect hui: {addr}")
    conn.settimeout(1.0)
    send_lock = threading.Lock()
    hangup_event = threading.Event()
    speaking_event = threading.Event()
    audio_queue = queue.Queue()
    call_state = {"uuid": ""}
    transfer_state = {"requested": False, "reason": ""}

    def transfer_to_human(reason: str) -> str:
        """Jab caller ka sawal knowledge base me na ho ya wo insaan se baat karna chahe, tab is function ko call karein."""
        transfer_state["requested"] = True
        transfer_state["reason"] = reason
        print(f"\n[SYSTEM ALERT: Human transfer requested! Reason: {reason}]\n")
        return "Call will be transferred to a human operator."

    chat = client.chats.create(
        model="gemini-3.5-flash-lite",
        config=types.GenerateContentConfig(
            system_instruction=system_instruction,
            tools=[transfer_to_human],
            temperature=0.3,
        ),
    )

    def reader_loop():
        while not hangup_event.is_set():
            header = recv_exact(conn, 3, hangup_event)
            if header is None:
                hangup_event.set()
                break

            msg_type, length = struct.unpack(">BH", header)
            payload = recv_exact(conn, length, hangup_event) if length > 0 else b""
            if payload is None:
                hangup_event.set()
                break

            if msg_type == MSG_HANGUP:
                print("📴 AudioSocket stream band hua (HANGUP / Redirect).")
                hangup_event.set()
                break
            elif msg_type == MSG_UUID and len(payload) == 16:
                call_state["uuid"] = str(uuid.UUID(bytes=payload))
                print(f"🔑 Call UUID: {call_state['uuid']}")
            elif msg_type == MSG_DTMF:
                print(f"🔢 DTMF digit: {payload.decode('ascii', errors='ignore')}")
            elif msg_type == MSG_ERROR:
                print(f"❌ AudioSocket Error code: {payload.hex()}")
                hangup_event.set()
                break
            elif msg_type == MSG_AUDIO:
                if not speaking_event.is_set():
                    audio_queue.put(payload)

    reader_thread = threading.Thread(target=reader_loop, daemon=True)
    reader_thread.start()

    try:
        # Step A: Opening greeting sunayein
        print(f"AI Agent (Greeting): {GREETING_TEXT}")
        greeting_pcm = text_to_speech_pcm(GREETING_TEXT)
        stream_pcm_to_asterisk(conn, send_lock, greeting_pcm, hangup_event, speaking_event)

        # Step B: Conversation loop
        while not hangup_event.is_set():
            wav_audio = record_utterance_from_queue(audio_queue, hangup_event)
            if wav_audio is None:
                break

            print("⏳ Awaaz samajh raha hoon (Sarvam STT)...")
            user_text = speech_to_text(wav_audio)
            if hangup_event.is_set():
                break

            if not user_text.strip():
                print("⚠️ Awaaz clear nahi aayi, dobara sun raha hoon.")
                continue

            print(f"Caller: {user_text}")
            ai_reply = ""
            for attempt in range(2):
                try:
                    response = chat.send_message(user_text)
                    ai_reply = (response.text or "").strip()
                    break
                except Exception as api_err:
                    print(f"⚠️ Gemini API Error (attempt {attempt + 1}): {api_err}")
                    if transfer_state["requested"]:
                        ai_reply = "जी, मैं आपकी कॉल अभी हमारे सर को ट्रांसफर कर रही हूँ।"
                        break
                    if attempt == 0:
                        time.sleep(1.0)
                    else:
                        ai_reply = "क्षमा करें, अभी लाइन थोड़ी व्यस्त है। कृपया एक बार दोबारा बोलिए।"

            if not ai_reply:
                if transfer_state["requested"]:
                    ai_reply = "जी, मैं आपकी कॉल अभी हमारे सर को ट्रांसफर कर रही हूँ।"
                else:
                    ai_reply = "क्षमा करें, कृपया अपनी बात दोबारा दोहराएँ।"

            print(f"AI Agent: {ai_reply}")
            reply_pcm = text_to_speech_pcm(ai_reply)
            stream_pcm_to_asterisk(conn, send_lock, reply_pcm, hangup_event, speaking_event)

            if transfer_state["requested"]:
                if hangup_event.is_set():
                    break
                print(f"🔀 Transfer execute kar raha hoon ({transfer_state['reason']}) -> Ext {TRANSFER_EXTENSION}...")
                transferred = transfer_call_via_ami(call_state["uuid"], TRANSFER_EXTENSION)
                if transferred:
                    time.sleep(0.2)
                    break
                else:
                    fallback_text = "क्षमा करें, अभी कॉल ट्रांसफर नहीं हो पाई। कृपया थोड़ी देर बाद दोबारा कॉल करें।"
                    print(f"AI Agent (Fallback): {fallback_text}")
                    fallback_pcm = text_to_speech_pcm(fallback_text)
                    stream_pcm_to_asterisk(conn, send_lock, fallback_pcm, hangup_event, speaking_event)
                    try:
                        send_packet(conn, send_lock, MSG_HANGUP)
                    except OSError:
                        pass
                    break

    except Exception as e:
        print(f"Call Handler Error: {e}")
    finally:
        hangup_event.set()
        try:
            conn.close()
        except OSError:
            pass
        reader_thread.join(timeout=1.5)
        print(f"Call session closed: {addr}\n")


def main():
    server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    server.bind((AUDIOSOCKET_HOST, AUDIOSOCKET_PORT))
    server.listen(5)

    print("======================================================")
    print(f"Asterisk AudioSocket AI Bot listening on {AUDIOSOCKET_HOST}:{AUDIOSOCKET_PORT}")
    print(f"AMI Transfer target: {AMI_HOST}:{AMI_PORT} -> {TRANSFER_CONTEXT},{TRANSFER_EXTENSION},1")
    print("MicroSIP se 500 dial karke test karein. Stop: Ctrl + C")
    print("======================================================")

    try:
        while True:
            conn, addr = server.accept()
            t = threading.Thread(target=handle_call, args=(conn, addr), daemon=True)
            t.start()
    except KeyboardInterrupt:
        print("\nServer band ho raha hai...")
    finally:
        server.close()


if __name__ == "__main__":
    main()

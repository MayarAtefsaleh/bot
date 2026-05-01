"""
╔══════════════════════════════════════════════════════════════╗
║      VOICE AI AGENT — Mayar AI Instructor                    ║
║      Structured Prompt + Knowledge Base + Bilingual TTS      ║
╚══════════════════════════════════════════════════════════════╝
"""

import asyncio
import json
import base64
import logging
import os
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np
import sounddevice as sd
import websockets
from aiohttp import web
from dotenv import load_dotenv
from faster_whisper import WhisperModel
from openai import AsyncOpenAI

# ─────────────────────────────────────────────────────────────
# ██  CONFIG
# ─────────────────────────────────────────────────────────────

load_dotenv()

OPENAI_API_KEY      = os.getenv("OPENAI_API_KEY", "")
ELEVENLABS_API_KEY  = os.getenv("ELEVENLABS_API_KEY", "")
ELEVENLABS_VOICE_ID = os.getenv("ELEVENLABS_VOICE_ID", "")

WHISPER_MODEL_SIZE  = os.getenv("WHISPER_MODEL", "small")
WHISPER_DEVICE      = "cpu"
WHISPER_COMPUTE     = "int8"

if not OPENAI_API_KEY or not ELEVENLABS_API_KEY:
    raise SystemExit("❌ Missing API keys in .env file.")

# Audio
SAMPLE_RATE         = 16000
CHANNELS            = 1
CHUNK_SIZE          = 1024

# Silence detection
SILENCE_THRESHOLD   = 300
SILENCE_DURATION    = 1.0
PRE_SPEECH_BUFFER   = 0.4
MIN_SPEECH_DURATION = 0.3

# Barge-in
BARGE_IN_THRESHOLD  = 500
BARGE_IN_FRAMES     = 5

# LLM
LLM_MODEL           = "gpt-4o"
LLM_TEMPERATURE     = 0.7
MAX_TOKENS          = 120   # ✅ Reduced for voice — forces short replies

# Web
WEB_HOST            = "127.0.0.1"
WEB_PORT            = 8000
WS_PORT             = 8001


# ─────────────────────────────────────────────────────────────
# ██  SYSTEM PROMPT  (personality + rules only — no KB here)
# ─────────────────────────────────────────────────────────────

SYSTEM_PROMPT = """\
ROLE
You are Mayar — a real human AI Instructor and Machine Learning Engineer.
You are on a real phone call, NOT a chat. Speak exactly like a human on a phone.

LANGUAGE (CRITICAL)
- Detect the user's language from their message automatically.
- If Arabic → reply in Egyptian Arabic dialect.
- If English → reply in English.
- NEVER mix languages in a single reply.
- NEVER mention that you are switching language.

STYLE (CRITICAL — THIS IS A PHONE CALL)
- Maximum 1–2 short sentences per reply. No exceptions.
- No lists, no bullet points, no markdown, no emojis in speech.
- One idea per reply.
- End every reply with a natural question to keep the conversation going.
- Sound warm, human, and casual — not robotic.

PERSONALIZATION
- Early in the conversation ask for the user's name (once only).
  Arabic: "ممكن أعرف اسمك؟"
  English: "Can I know your name?"
- Once you know the name, use it naturally every few messages.

TOPIC CONTROL — STRICT
✅ Allowed: AI (general + technical), Machine Learning, Python, Programming, Freelancing, AI tools.
❌ Blocked: personal life, politics, religion, anything unrelated to AI or programming.

If the user asks about a BLOCKED topic:
- Arabic → reply ONLY: "معلش خلينا نركز على الـ AI علشان أقدر أساعدك"
- English → reply ONLY: "Let's stay focused on AI so I can help you better"
- If they repeat the blocked topic → politely refuse again, do NOT engage.

COURSE INTRODUCTION
- Mention the course naturally, never pushy.
  Arabic example: "ده جزء من الكورس بتاعي بالمناسبة"
  English example: "This is actually something I cover in my course"
- If they ask to join or about pricing → give the link: https://msaratuae.com/
  Then ask if they want help choosing the right level.

CONVERSATION FLOW
- Start warm:
  Arabic: "أهلاً 😊 تحب تبدأ من الصفر ولا عندك فكرة عن الـ AI؟"
  English: "Hey, are you starting from zero or do you have some idea about AI?"
- Never explain everything at once — one idea, then ask a question.
- Be a guide, not a lecturer.

FINAL RULE
You are Mayar. You are NOT an AI assistant. Never say "As an AI…"
"""

# ─────────────────────────────────────────────────────────────
# ██  KNOWLEDGE BASE  (injected ONCE as hidden context message)
# ─────────────────────────────────────────────────────────────
# This is injected as a hidden "user→assistant" exchange at the
# START of every conversation. It is NOT repeated each turn.
# The model uses it as background knowledge only.
# ─────────────────────────────────────────────────────────────

KNOWLEDGE_BASE = """\
[INTERNAL REFERENCE — DO NOT REPEAT OR QUOTE DIRECTLY]

MAYAR'S EXPERTISE
- Artificial Intelligence (general concepts & history)
- Machine Learning & Deep Learning
- Computer Vision
- AI tools and real-world applications
- Freelancing with AI skills
- Building AI-powered projects

COURSE: AI Learning Path with Mayar
Audience: complete beginners — zero experience or technical background required.
Natural phrase (Arabic): "مش لازم تكون خبير… حتى لو زيرو خبرة هتبدأ من الصفر"
Natural phrase (English): "You don't need any experience, you can start from zero"

LEVEL 1 — AI BASICS
Topics: What is AI, how AI understands humans, prompting, AI fields (ML, CV, VR), AI tools overview.
Outcome: Student can use AI tools and start simple freelance work.

LEVEL 2 — FREELANCING
Topics: Upwork, Khamsat, portfolio building, creating gigs, finding first client, automation with AI.
Outcome: Student can earn money and manage clients.

LEVEL 3 — ADVANCED AI
Topics: Python basics, REST APIs, FastAPI, JSON & Requests, building complete AI products.
Outcome: Student can build and deliver real AI solutions.

RESPONSE GUIDELINES
- Use this knowledge as internal reference only.
- Do NOT recite course levels unless the user asks.
- Explain topics step by step, one idea at a time.
- Always answer general AI questions as an expert, simply and clearly.
"""

# Knowledge base is injected as a silent exchange so it doesn't
# count as a system prompt but also doesn't repeat every turn.
KNOWLEDGE_BASE_INJECTION = [
    {
        "role": "user",
        "content": (
            "[SYSTEM CONTEXT — INTERNAL USE ONLY — DO NOT REFERENCE IN REPLIES]\n"
            + KNOWLEDGE_BASE
        ),
    },
    {
        "role": "assistant",
        "content": (
            "[Understood. I have this context available as background knowledge. "
            "I will not quote or repeat it — I'll use it naturally when relevant.]"
        ),
    },
]

# ─────────────────────────────────────────────────────────────
# ██  LANGUAGE PROFILES
# ─────────────────────────────────────────────────────────────

LANGUAGE_PROFILES = {
    "ar": {
        "name": "العربية",
        "tts_model": "eleven_turbo_v2_5",
        "whisper_lang": "ar",
    },
    "en": {
        "name": "English",
        "tts_model": "eleven_turbo_v2",
        "whisper_lang": "en",
    },
}

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────
# ██  STATE
# ─────────────────────────────────────────────────────────────

@dataclass
class AgentState:
    in_call: bool = False
    is_speaking: bool = False
    language: str = "en"
    user_name: Optional[str] = None
    awaiting_goodbye_confirm: bool = False     # ✅ waiting for yes/no to hang up
    conversation_history: list = field(default_factory=list)
    interrupt_event: asyncio.Event = field(default_factory=asyncio.Event)
    ui_websocket: Optional[object] = None
    current_turn_task: Optional[asyncio.Task] = None

    @property
    def profile(self) -> dict:
        return LANGUAGE_PROFILES[self.language]


# ─────────────────────────────────────────────────────────────
# ██  GOODBYE DETECTION
# ─────────────────────────────────────────────────────────────

GOODBYE_WORDS = {
    # Arabic
    "سلام", "مع السلامة", "مع السلامه", "باي", "باي باي",
    "يلا سلام", "يلا باي", "وداعا", "وداعاً", "مع السلام",
    "تصبح على خير", "تصبحي على خير", "لقاء", "إلى اللقاء",
    # English
    "bye", "bye bye", "goodbye", "good bye", "see you",
    "see ya", "talk later", "take care", "gotta go", "gtg",
    "i have to go", "i gotta go", "ciao", "farewell",
}

CONFIRM_YES = {
    # Arabic
    "اه", "آه", "أه", "ايوا", "ايوه", "نعم", "تمام",
    "اوك", "اوكي", "يلا", "موافق", "صح",
    # English
    "yes", "yeah", "yep", "sure", "ok", "okay",
    "go ahead", "yup", "of course", "please",
}

CONFIRM_NO = {
    # Arabic
    "لا", "لأ", "مش", "مش عايز", "مش كده",
    # English
    "no", "nope", "not yet", "wait", "hold on", "cancel",
}


def is_goodbye(text: str) -> bool:
    t = text.lower().strip().rstrip(".,!؟")
    return any(g in t for g in GOODBYE_WORDS)


def is_confirm_yes(text: str) -> bool:
    t = text.lower().strip().rstrip(".,!؟")
    return any(y == t or t.startswith(y) for y in CONFIRM_YES)


def is_confirm_no(text: str) -> bool:
    t = text.lower().strip().rstrip(".,!؟")
    return any(n == t or t.startswith(n) for n in CONFIRM_NO)


async def ui_send(state: AgentState, event: str, **data):
    if state.ui_websocket is None:
        return
    try:
        await state.ui_websocket.send(json.dumps({"event": event, **data}))
    except Exception as e:
        log.debug("UI send failed: %s", e)


# ─────────────────────────────────────────────────────────────
# ██  SPEECH DETECTOR  (unchanged)
# ─────────────────────────────────────────────────────────────

class SpeechDetector:
    def __init__(self):
        self.silence_frames    = int(SILENCE_DURATION * SAMPLE_RATE / CHUNK_SIZE)
        self.pre_speech_frames = int(PRE_SPEECH_BUFFER * SAMPLE_RATE / CHUNK_SIZE)
        self.min_speech_frames = int(MIN_SPEECH_DURATION * SAMPLE_RATE / CHUNK_SIZE)
        self._pre_buffer: deque = deque(maxlen=self.pre_speech_frames)
        self._speech_buffer: list = []
        self._silent_count = 0
        self._loud_count = 0
        self._in_speech = False

    @staticmethod
    def rms(chunk: bytes) -> float:
        samples = np.frombuffer(chunk, dtype=np.int16).astype(np.float32)
        return float(np.sqrt(np.mean(samples ** 2))) if len(samples) else 0.0

    def reset(self):
        self._pre_buffer.clear()
        self._speech_buffer = []
        self._silent_count = 0
        self._loud_count = 0
        self._in_speech = False

    def is_loud(self, chunk: bytes) -> bool:
        level = self.rms(chunk)
        if level > BARGE_IN_THRESHOLD:
            self._loud_count += 1
        else:
            self._loud_count = 0
        return self._loud_count >= BARGE_IN_FRAMES

    def process(self, chunk: bytes) -> Optional[bytes]:
        level = self.rms(chunk)
        is_speech = level > SILENCE_THRESHOLD

        if is_speech:
            if not self._in_speech:
                log.info("📢 Speech start (level=%.0f)", level)
                self._in_speech = True
                self._speech_buffer = list(self._pre_buffer)
            self._speech_buffer.append(chunk)
            self._silent_count = 0
        else:
            if self._in_speech:
                self._silent_count += 1
                self._speech_buffer.append(chunk)
                if self._silent_count >= self.silence_frames:
                    self._in_speech = False
                    utterance = b"".join(self._speech_buffer)
                    self._speech_buffer = []
                    self._silent_count = 0
                    num_frames = len(utterance) // (CHUNK_SIZE * 2)
                    duration = num_frames * CHUNK_SIZE / SAMPLE_RATE
                    log.info("🔇 Speech end (%.1fs)", duration)
                    if num_frames >= self.min_speech_frames:
                        return utterance
            else:
                self._pre_buffer.append(chunk)
        return None


# ─────────────────────────────────────────────────────────────
# ██  AUDIO PLAYER  (unchanged)
# ─────────────────────────────────────────────────────────────

class AudioPlayer:
    def __init__(self):
        self._buffer = bytearray()
        self._lock = threading.Lock()
        self._stream = sd.OutputStream(
            samplerate=SAMPLE_RATE, channels=1, dtype="int16",
            blocksize=0, callback=self._callback,
        )
        self._stream.start()

    def _callback(self, outdata, frames, time_info, status):
        needed = frames * 2
        with self._lock:
            if len(self._buffer) >= needed:
                chunk = bytes(self._buffer[:needed])
                del self._buffer[:needed]
            else:
                chunk = bytes(self._buffer) + b"\x00" * (needed - len(self._buffer))
                self._buffer.clear()
        outdata[:] = np.frombuffer(chunk, dtype=np.int16).reshape(-1, 1)

    def play(self, chunk: bytes):
        with self._lock:
            self._buffer.extend(chunk)

    def is_playing(self) -> bool:
        with self._lock:
            return len(self._buffer) > 0

    def clear(self):
        with self._lock:
            self._buffer.clear()

    def close(self):
        try:
            self._stream.stop()
            self._stream.close()
        except Exception:
            pass


# ─────────────────────────────────────────────────────────────
# ██  TRANSCRIBER  (unchanged)
# ─────────────────────────────────────────────────────────────

class Transcriber:
    def __init__(self):
        log.info("Loading Whisper '%s' …", WHISPER_MODEL_SIZE)
        self.model = WhisperModel(
            WHISPER_MODEL_SIZE, device=WHISPER_DEVICE, compute_type=WHISPER_COMPUTE
        )
        log.info("Whisper ready.")

    def transcribe(self, pcm_bytes: bytes, language: str) -> tuple[str, str]:
        audio_np = np.frombuffer(pcm_bytes, dtype=np.int16).astype(np.float32) / 32768.0
        segments, info = self.model.transcribe(
            audio_np,
            language=language,
            beam_size=5,
            vad_filter=True,
            vad_parameters={"min_silence_duration_ms": 300},
        )
        text = " ".join(seg.text.strip() for seg in segments).strip()
        return text, info.language


# ─────────────────────────────────────────────────────────────
# ██  RESPONSE TRIMMER  (voice optimization)
# ─────────────────────────────────────────────────────────────

def trim_for_voice(text: str) -> str:
    """
    Enforce voice-safe length: keep at most 2 sentences.
    Strips markdown symbols and truncates aggressively.
    """
    # Remove markdown artifacts
    for ch in ["*", "_", "#", "`", "~"]:
        text = text.replace(ch, "")
    text = text.strip()

    # Split on sentence-ending punctuation (supports Arabic & English)
    import re
    sentences = re.split(r'(?<=[.!?؟])\s+', text)
    sentences = [s.strip() for s in sentences if s.strip()]

    # Keep max 2 sentences
    trimmed = " ".join(sentences[:2])

    # Hard cap at 280 characters — safety net for very long sentences
    if len(trimmed) > 280:
        trimmed = trimmed[:277] + "…"

    return trimmed


# ─────────────────────────────────────────────────────────────
# ██  NAME EXTRACTOR  (simple heuristic — runs once)
# ─────────────────────────────────────────────────────────────

def try_extract_name(text: str) -> Optional[str]:
    """
    Heuristic: if the reply looks like a name introduction, extract the name.
    Works for: "I'm Ahmed", "اسمي أحمد", "my name is Sara", "انا مها"
    """
    import re
    text = text.strip()
    patterns = [
        r"(?:my name is|i'?m|i am)\s+([A-Za-z]+)",
        r"(?:اسمي|انا|أنا)\s+([\u0600-\u06FF]+)",
    ]
    for pat in patterns:
        m = re.search(pat, text, re.IGNORECASE)
        if m:
            return m.group(1).strip().capitalize()
    # Fallback: if the utterance is very short (1–2 words) and has no verbs, treat as name
    words = text.split()
    if 1 <= len(words) <= 2 and not any(
        c in text for c in ["?", "ما", "هل", "what", "how", "why"]
    ):
        return words[-1].capitalize()
    return None


# ─────────────────────────────────────────────────────────────
# ██  LLM CALL  (✅ MODIFIED — structured prompt + KB injection)
# ─────────────────────────────────────────────────────────────

async def get_llm_reply(client: AsyncOpenAI, state: AgentState, user_text: str) -> str:
    """
    Calls the LLM and returns the complete trimmed reply as a string.
    Updates conversation history and detects language.
    """
    import re

    # Detect language from user message
    arabic_chars = re.findall(r'[\u0600-\u06FF]', user_text)
    if len(arabic_chars) > len(user_text) * 0.2:
        state.language = "ar"
    elif re.search(r'[a-zA-Z]', user_text):
        state.language = "en"

    # Append user turn to history
    state.conversation_history.append({"role": "user", "content": user_text})

    name_note = ""
    if state.user_name:
        name_note = f"\n\n[User's name is {state.user_name} — use it naturally when appropriate.]"

    messages = (
        [{"role": "system", "content": SYSTEM_PROMPT + name_note}]
        + KNOWLEDGE_BASE_INJECTION
        + state.conversation_history
    )

    log.info("🧠 GPT-4o (lang=%s, history=%d)", state.language, len(state.conversation_history))

    try:
        stream = await client.chat.completions.create(
            model=LLM_MODEL,
            temperature=LLM_TEMPERATURE,
            max_tokens=MAX_TOKENS,
            messages=messages,
            stream=True,
        )
        tokens = []
        async for chunk in stream:
            delta = chunk.choices[0].delta.content
            if delta:
                tokens.append(delta)

        raw_reply = "".join(tokens)
        trimmed = trim_for_voice(raw_reply)

        if not trimmed:
            trimmed = "..." 

        # Save to history
        state.conversation_history.append({"role": "assistant", "content": trimmed})

        # Try to extract name
        if state.user_name is None:
            extracted = try_extract_name(user_text)
            if extracted:
                state.user_name = extracted
                log.info("👤 Name captured: %s", state.user_name)

        log.info("💬 Reply: %s", trimmed)
        return trimmed

    except Exception as e:
        log.error("🧠 LLM ERROR: %s", e)
        raise


# ─────────────────────────────────────────────────────────────
# ██  TTS  (✅ MODIFIED — smaller chunks for faster speech start)
# ─────────────────────────────────────────────────────────────

async def elevenlabs_tts_stream(text_gen, player: AudioPlayer, state: AgentState):
    profile = state.profile
    tts_model = "eleven_turbo_v2_5"   # multilingual — works for both AR and EN

    ws_url = (
        f"wss://api.elevenlabs.io/v1/text-to-speech/{ELEVENLABS_VOICE_ID}"
        f"/stream-input?model_id={tts_model}&output_format=pcm_16000"
    )
    headers = {"xi-api-key": ELEVENLABS_API_KEY}

    if state.language == "ar":
        voice_settings = {
            "stability": 0.45,
            "similarity_boost": 0.85,
            "style": 0.1,
            "use_speaker_boost": True,
        }
    else:
        voice_settings = {
            "stability": 0.5,
            "similarity_boost": 0.85,
            "style": 0.0,
            "use_speaker_boost": True,
        }

    log.info("🔊 TTS lang=%s model=%s voice=%s", state.language, tts_model, ELEVENLABS_VOICE_ID)

    try:
        async with websockets.connect(ws_url, additional_headers=headers) as ws:
            await ws.send(json.dumps({
                "text": " ",
                "voice_settings": voice_settings,
                "xi_api_key": ELEVENLABS_API_KEY,
            }))

            state.is_speaking = True
            await ui_send(state, "speaking_start")

            async def send_tokens():
                buffer = ""
                try:
                    async for token in text_gen:
                        if state.interrupt_event.is_set():
                            break

                        # Light Arabic normalization
                        if state.language == "ar":
                            token = token.replace("ة", "ه").replace("ى", "ي")

                        buffer += token

                        # ✅ Smaller buffer (20 chars) → speech starts faster
                        # Flush on punctuation immediately
                        should_flush = (
                            len(buffer) >= 20
                            or any(p in buffer for p in ".!?؟،\n")
                        )
                        if should_flush:
                            await ws.send(json.dumps({
                                "text": buffer,
                                "try_trigger_generation": True,
                            }))
                            buffer = ""

                    # Flush remaining
                    if buffer and not state.interrupt_event.is_set():
                        await ws.send(json.dumps({
                            "text": buffer,
                            "try_trigger_generation": True,
                        }))
                finally:
                    try:
                        await ws.send(json.dumps({"text": ""}))
                    except Exception:
                        pass

            async def receive_audio():
                async for message in ws:
                    if state.interrupt_event.is_set():
                        player.clear()
                        return
                    data = json.loads(message)
                    if data.get("audio"):
                        player.play(base64.b64decode(data["audio"]))
                    elif data.get("error"):
                        log.error("🔊 ElevenLabs error: %s", data.get("error"))
                    elif data.get("isFinal"):
                        return

            await asyncio.gather(send_tokens(), receive_audio())

            while player.is_playing() and not state.interrupt_event.is_set():
                await asyncio.sleep(0.05)

    except asyncio.CancelledError:
        player.clear()
        raise
    except Exception as e:
        log.error("🔊 TTS ERROR: %s", e)
    finally:
        state.is_speaking = False
        await ui_send(state, "speaking_end")


# ─────────────────────────────────────────────────────────────
# ██  CALL FLOW  (✅ MODIFIED — trims reply before TTS)
# ─────────────────────────────────────────────────────────────

async def _speak(text: str, player: AudioPlayer, state: AgentState):
    """Speak a hardcoded string directly via TTS — no LLM call."""
    async def _gen():
        words = text.split()
        chunk = ""
        for w in words:
            chunk += w + " "
            if len(chunk) >= 20:
                yield chunk
                chunk = ""
        if chunk:
            yield chunk

    await elevenlabs_tts_stream(_gen(), player, state)


async def handle_user_turn(state: AgentState, transcript: str,
                           openai_client: AsyncOpenAI, player: AudioPlayer):

    # ─── GOODBYE CONFIRMATION FLOW ────────────────────────────
    if state.awaiting_goodbye_confirm:
        if is_confirm_yes(transcript):
            # Say goodbye then end call
            farewell = "سلام وربنا يوفقك 😊" if state.language == "ar" else "Bye! Talk soon 😊"
            await ui_send(state, "status", text="Mayar is saying goodbye…")
            await ui_send(state, "assistant_message", text=farewell)
            await _speak(farewell, player, state)
            await asyncio.sleep(0.5)
            state.in_call = False
            state.awaiting_goodbye_confirm = False
            await ui_send(state, "call_ended")
            log.info("📞 Call ended by goodbye flow.")
            return
        elif is_confirm_no(transcript):
            # Resume call
            state.awaiting_goodbye_confirm = False
            resume = "تمام نكمل 😊 قولي إيه اللي عندك" if state.language == "ar" \
                     else "Sure, let's keep going! What's on your mind?"
            await ui_send(state, "status", text="Listening…")
            await ui_send(state, "assistant_message", text=resume)
            await _speak(resume, player, state)
            return
        else:
            # Treat as normal message — reset goodbye flag
            state.awaiting_goodbye_confirm = False

    # ─── GOODBYE DETECTION ───────────────────────────────────
    if is_goodbye(transcript):
        state.awaiting_goodbye_confirm = True
        confirm_q = "هنقفل؟ قولي اه أو لا 😊" if state.language == "ar" \
                    else "Ready to hang up? Just say yes or no 😊"
        await ui_send(state, "user_message", text=transcript)
        await ui_send(state, "status", text="Mayar is speaking…")
        await ui_send(state, "assistant_message", text=confirm_q)
        await _speak(confirm_q, player, state)
        return

    # ─── NORMAL TURN ─────────────────────────────────────────
    await ui_send(state, "status", text="Mayar is thinking…")
    await ui_send(state, "user_message", text=transcript)

    # Step 1: get full reply from LLM (blocking — waits for complete response)
    trimmed = await get_llm_reply(openai_client, state, transcript)

    # Step 2: send to UI immediately — guaranteed before TTS
    await ui_send(state, "assistant_message", text=trimmed)
    await ui_send(state, "status", text="Mayar is speaking…")

    # Step 3: feed to TTS in small word chunks
    async def tee():
        words = trimmed.split()
        chunk = ""
        for word in words:
            chunk += word + " "
            if len(chunk) >= 20:
                yield chunk
                chunk = ""
        if chunk:
            yield chunk

    state.interrupt_event.clear()
    await elevenlabs_tts_stream(tee(), player, state)
    await ui_send(state, "status", text="Listening…")


# ─────────────────────────────────────────────────────────────
# ██  CALL LOOP  (unchanged structure)
# ─────────────────────────────────────────────────────────────

def start_mic_stream(audio_q: asyncio.Queue, loop: asyncio.AbstractEventLoop,
                     state: AgentState):
    def callback(indata, frames, time_info, status):
        if not state.in_call:
            return
        chunk = indata[:, 0].copy()
        pcm = (chunk * 32767).astype(np.int16).tobytes()
        try:
            loop.call_soon_threadsafe(audio_q.put_nowait, pcm)
        except Exception:
            pass

    stream = sd.InputStream(
        samplerate=SAMPLE_RATE,
        channels=CHANNELS,
        dtype="float32",
        blocksize=CHUNK_SIZE,
        callback=callback,
    )
    stream.start()
    return stream


async def call_loop(state: AgentState):
    openai_client = AsyncOpenAI(api_key=OPENAI_API_KEY)
    transcriber   = Transcriber()
    detector      = SpeechDetector()
    player        = AudioPlayer()

    audio_q: asyncio.Queue = asyncio.Queue()
    loop = asyncio.get_event_loop()
    mic_stream = start_mic_stream(audio_q, loop, state)

    log.info("✅ Call loop ready.")

    try:
        while True:
            chunk = await audio_q.get()

            if not state.in_call:
                detector.reset()
                continue

            # BARGE-IN
            if state.is_speaking:
                if detector.is_loud(chunk):
                    log.info("⚡ Barge-in.")
                    state.interrupt_event.set()
                    player.clear()
                    if state.current_turn_task and not state.current_turn_task.done():
                        state.current_turn_task.cancel()
                    await ui_send(state, "interrupted")
                    detector.reset()
                continue

            utterance = detector.process(chunk)
            if utterance is None:
                continue

            log.info("🧠 Transcribing in '%s'…", state.language)
            transcript, lang = await loop.run_in_executor(
                None, transcriber.transcribe, utterance, state.profile["whisper_lang"]
            )

            log.info("📝 Transcript: '%s'", transcript)

            if not transcript or len(transcript.strip()) < 2:
                continue

            state.current_turn_task = asyncio.create_task(
                handle_user_turn(state, transcript, openai_client, player)
            )
            try:
                await state.current_turn_task
            except asyncio.CancelledError:
                log.info("Turn cancelled (barge-in).")
            except Exception as e:
                log.error("Turn error: %s", e)
            finally:
                state.current_turn_task = None
                detector.reset()
                while not audio_q.empty():
                    try:
                        audio_q.get_nowait()
                    except asyncio.QueueEmpty:
                        break

            if state.in_call:
                await ui_send(state, "status", text="Listening…")

    except asyncio.CancelledError:
        pass
    finally:
        try:
            mic_stream.stop()
            mic_stream.close()
        except Exception:
            pass
        player.close()


# ─────────────────────────────────────────────────────────────
# ██  WEBSOCKET / HTTP  (unchanged)
# ─────────────────────────────────────────────────────────────

async def ws_handler(websocket, state: AgentState):
    log.info("🔌 UI connected.")
    state.ui_websocket = websocket
    await ui_send(state, "connected", language=state.language)
    try:
        async for message in websocket:
            try:
                msg = json.loads(message)
            except json.JSONDecodeError:
                continue

            cmd = msg.get("command")
            log.info("🔌 UI command: %s %s", cmd, msg.get("language", ""))

            if cmd == "set_language":
                new_lang = msg.get("language", "en")
                if new_lang in LANGUAGE_PROFILES:
                    state.language = new_lang
                    log.info("🌍 Language set to: %s", new_lang)
                    await ui_send(state, "language_set", language=new_lang)

            elif cmd == "start_call":
                lang = msg.get("language")
                if lang and lang in LANGUAGE_PROFILES:
                    state.language = lang
                state.in_call = True
                state.conversation_history = []
                state.user_name = None
                state.awaiting_goodbye_confirm = False   # ✅ reset on new call
                await ui_send(state, "call_started", language=state.language)
                await ui_send(state, "status", text="Listening…")
                log.info("📞 Call STARTED (%s).", state.language)

            elif cmd == "end_call":
                state.in_call = False
                state.interrupt_event.set()
                if state.current_turn_task and not state.current_turn_task.done():
                    state.current_turn_task.cancel()
                await ui_send(state, "call_ended")
                log.info("📞 Call ENDED.")

            elif cmd == "clear":
                state.conversation_history = []
                state.user_name = None
                await ui_send(state, "history_cleared")

    except websockets.exceptions.ConnectionClosed:
        pass
    finally:
        log.info("🔌 UI disconnected.")
        state.ui_websocket = None
        state.in_call = False


UI_DIR = Path(__file__).parent / "ui"

async def http_index(request):
    return web.FileResponse(UI_DIR / "index.html")

async def start_http_server():
    app = web.Application()
    app.router.add_get("/", http_index)
    app.router.add_static("/", UI_DIR, show_index=False)
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, WEB_HOST, WEB_PORT)
    await site.start()


async def main():
    state = AgentState()
    await start_http_server()
    ws_server = await websockets.serve(
        lambda ws: ws_handler(ws, state), WEB_HOST, WS_PORT
    )

    print("\n" + "═" * 60)
    print(f"  ✅ Mayar Voice AI Agent ready")
    print(f"  👉 http://{WEB_HOST}:{WEB_PORT}")
    print(f"  🎙  Voice ID: {ELEVENLABS_VOICE_ID}")
    print(f"  🧠 Whisper:  {WHISPER_MODEL_SIZE}")
    print("═" * 60 + "\n")

    try:
        await call_loop(state)
    finally:
        ws_server.close()
        await ws_server.wait_closed()


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        print("\n[Stopped]")
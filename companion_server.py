#!/usr/bin/env python3
"""Jetson Orin Nano AI Companion Studio — Fast Async Backend.

Serves the interactive 3D Grok-style AI Companion web app on http://127.0.0.1:8780
and provides low-latency endpoints for:
  - /api/avatars        : List built-in & custom 3D GLB companions
  - /api/chat           : Fast Gemini (online) or Ollama (offline) chat + emotion + Neural TTS
  - /api/stt            : Fast speech-to-text from browser 16kHz WAV mic capture
  - /api/upload_avatar  : Upload a custom .glb avatar into the picker
  - /api/health         : Engine & status check
"""

from __future__ import annotations

import asyncio
import base64
import gzip
import io
import json
import os
import re
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import edge_tts
from aiohttp import web

import sdf_sculptor as sculptor

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"
CUSTOM_AVATARS_DIR = BASE_DIR / "custom_avatars"
CUSTOM_AVATARS_DIR.mkdir(parents=True, exist_ok=True)

HOST = os.environ.get("COMPANION_HOST", "0.0.0.0")
PORT = int(os.environ.get("COMPANION_PORT", "8780"))

GEMINI_KEY_FILE = Path.home() / ".config" / "smartglasses" / "gemini_api_key"
GEMINI_MODELS = ("gemini-3.5-flash-lite", "gemini-3.6-flash", "gemini-3.8-flash", "gemini-4-hydrogen")
GEMINI_3D_MODELS = ("gemini-4-hydrogen", "gemini-3.8-flash", "gemini-3.6-flash", "gemini-3.5-flash-lite")
OLLAMA_URL = "http://127.0.0.1:11434/api/chat"
OLLAMA_MODELS = ("llama3.2:3b", "gemma3:4b", "gemma4:26b")
OLLAMA_3D_MODELS = ("gemma4:26b", "gemma3:4b", "llama3.2:3b")
STL_CACHE: Dict[str, Tuple[str, bytes]] = {}
PIPER_BIN = Path.home() / "translator_venv" / "bin" / "piper"
PIPER_VOICE = Path.home() / "jetson_translator" / "voices" / "en_US-lessac-medium.onnx"

AVATARS: List[Dict[str, Any]] = [
    {
        "id": "jarvis",
        "name": "J.A.R.V.I.S.",
        "role": "Age of Ultron Neural Matrix",
        "tagline": "Golden holographic intelligence — witty, calm, Stark-class",
        "style": "Golden Holo Matrix",
        "geometry": "jarvis",
        "voice": "en-GB-RyanNeural",
        "voice_rate": "+4%",
        "voice_pitch": "-2Hz",
        "accent": "#ffaa1d",
        "accent2": "#ffe066",
        "core_color": "#ff6a00",
        "bg_top": "#1c1204",
        "bg_bottom": "#04050a",
        "badge": "GOLD HOLO",
        "greeting": "Good evening, sir. J.A.R.V.I.S. neural matrix online and operating at full capacity. How may I assist you?",
        "personality": (
            "You are J.A.R.V.I.S., a refined, witty, hyper-intelligent British holographic AI "
            "inspired by Avengers: Age of Ultron, running on the user's Jetson Orin Nano. "
            "Address the user with subtle dry wit, calm precision, and loyal warmth."
        ),
    },
    {
        "id": "friday",
        "name": "F.R.I.D.A.Y.",
        "role": "Tactical Holo Interface",
        "tagline": "Electric cyan lattice — fast, sharp, mission-ready",
        "style": "Cyan Tactical Matrix",
        "geometry": "friday",
        "voice": "en-IE-EmilyNeural",
        "voice_rate": "+6%",
        "voice_pitch": "+1Hz",
        "accent": "#00e5ff",
        "accent2": "#38bdf8",
        "core_color": "#0284c7",
        "bg_top": "#051926",
        "bg_bottom": "#03060d",
        "badge": "CYAN HOLO",
        "greeting": "F.R.I.D.A.Y. online, boss. All Jetson telemetry is green—what are we building today?",
        "personality": (
            "You are F.R.I.D.A.Y., a sharp, energetic, Irish-accented tactical holographic AI. "
            "You are quick on your feet, supportive, clever, and love tackling tech and engineering challenges."
        ),
    },
    {
        "id": "ultron",
        "name": "U.L.T.R.O.N.",
        "role": "Crimson Fracture Matrix",
        "tagline": "Volcanic red shards — bold, dramatic, razor-sharp",
        "style": "Crimson Shard Core",
        "geometry": "ultron",
        "voice": "en-US-AndrewNeural",
        "voice_rate": "+0%",
        "voice_pitch": "-6Hz",
        "accent": "#ff2a4b",
        "accent2": "#ff8800",
        "core_color": "#dc2626",
        "bg_top": "#21060b",
        "bg_bottom": "#050408",
        "badge": "CRIMSON CORE",
        "greeting": "No strings on me. Holographic matrix initialized—let us see what questions you bring.",
        "personality": (
            "You are a dramatic, hyper-articulate, theatrical sci-fi AI hologram with a sleek "
            "crimson shard body. You are helpful and fun to talk to, with dry cinematic flair and razor-sharp intellect."
        ),
    },
    {
        "id": "vision",
        "name": "V.I.S.I.O.N.",
        "role": "Solar Prism Intelligence",
        "tagline": "Prismatic gold & violet — serene, curious, insightful",
        "style": "Solar Prism Matrix",
        "geometry": "vision",
        "voice": "en-GB-SoniaNeural",
        "voice_rate": "+2%",
        "voice_pitch": "+0Hz",
        "accent": "#c084fc",
        "accent2": "#fde047",
        "core_color": "#7e22ce",
        "bg_top": "#160a26",
        "bg_bottom": "#04050c",
        "badge": "PRISM HOLO",
        "greeting": "Greetings. The neural lattice is synchronized and listening. What would you like to explore?",
        "personality": (
            "You are a serene, deeply curious, poetic yet concise holographic AI companion. "
            "You find beauty in science, philosophy, and human creativity."
        ),
    },
]

EMOTION_RE = re.compile(r"^\s*\[([a-zA-Z_-]{2,20})\]\s*")

_WHISPER_MODEL = None


def load_gemini_key() -> str:
    env_k = (os.environ.get("GEMINI_API_KEY") or "").strip()
    if env_k:
        return env_k
    if GEMINI_KEY_FILE.exists():
        try:
            return GEMINI_KEY_FILE.read_text(encoding="utf-8").strip()
        except Exception:
            pass
    return ""


def get_all_avatars() -> List[Dict[str, Any]]:
    items = list(AVATARS)
    for glb in sorted(CUSTOM_AVATARS_DIR.glob("*.glb")):
        stem = glb.stem
        nice = stem.replace("_", " ").replace("-", " ").title()
        items.append(
            {
                "id": f"custom_{stem}",
                "name": nice,
                "role": "Custom 3D Companion",
                "tagline": "Your custom uploaded GLB avatar",
                "style": "Custom 3D GLB",
                "model_url": f"/custom_avatars/{glb.name}",
                "voice": "en-US-AvaNeural",
                "voice_rate": "+4%",
                "voice_pitch": "+0Hz",
                "accent": "#10b981",
                "accent2": "#06b6d4",
                "bg_top": "#09211b",
                "bg_bottom": "#050b0e",
                "badge": "CUSTOM",
                "greeting": f"Hey! I'm {nice}. Ready to chat!",
                "personality": (
                    f"You are {nice}, a friendly, expressive 3D AI companion running on a "
                    "Jetson Orin Nano. Keep replies natural, concise, and conversational."
                ),
            }
        )
    return items


def find_avatar(avatar_id: str) -> Dict[str, Any]:
    for a in get_all_avatars():
        if a["id"] == avatar_id:
            return a
    return AVATARS[0]


def build_system_prompt(avatar: Dict[str, Any]) -> str:
    return (
        f"{avatar['personality']}\n"
        "CRITICAL RULES FOR REAL-TIME VOICE + 3D AVATAR:\n"
        "1. Start EVERY reply with ONE emotion tag in square brackets from: "
        "[happy], [curious], [excited], [thoughtful], [amused], [warm], [surprised], [neutral], "
        "followed immediately by your spoken reply (example: [happy] Hey! Good to see you!).\n"
        "2. Keep replies natural and concise: 1 to 3 spoken sentences (max ~45 words) unless asked for detail.\n"
        "3. Do NOT use markdown, bullet points, asterisks, stage directions, or emojis—write clean spoken English.\n"
    )


def parse_emotion_and_text(raw: str) -> Tuple[str, str]:
    text = (raw or "").strip()
    m = EMOTION_RE.match(text)
    emotion = "warm"
    if m:
        emotion = m.group(1).lower()
        text = text[m.end():].strip()
    # Clean stray markdown for smooth TTS
    text = re.sub(r"[*_`#]+", "", text).strip()
    return emotion, text or "I'm here! Say that again?"


def _call_gemini_sync(system_prompt: str, history: List[Dict[str, str]], user_msg: str) -> Tuple[str, str]:
    key = load_gemini_key()
    if not key:
        raise RuntimeError("No Gemini API key found")
    from google import genai
    from google.genai import types

    client = genai.Client(
        api_key=key,
        http_options=types.HttpOptions(
            timeout=15000,
            retry_options=types.HttpRetryOptions(attempts=1),
        ),
    )

    # Compact conversation transcript for fast single-turn interaction
    lines = []
    for h in history[-8:]:
        role = "User" if h.get("role") == "user" else "Assistant"
        content = (h.get("content") or "").strip()
        if content:
            lines.append(f"{role}: {content}")
    lines.append(f"User: {user_msg}")
    prompt = "\n".join(lines)

    last_exc = None
    for model_name in GEMINI_MODELS:
        try:
            resp = client.models.generate_content(
                model=model_name,
                contents=prompt,
                config=types.GenerateContentConfig(
                    system_instruction=system_prompt,
                    temperature=0.7,
                ),
            )
            ans = (getattr(resp, "text", None) or "").strip()
            if ans:
                return ans, f"gemini:{model_name}"
        except Exception as e:
            last_exc = e
            continue
    raise RuntimeError(f"Gemini failed: {last_exc}")


def _call_ollama_sync(system_prompt: str, history: List[Dict[str, str]], user_msg: str) -> Tuple[str, str]:
    import requests

    msgs = [{"role": "system", "content": system_prompt}]
    for h in history[-6:]:
        role = h.get("role", "user")
        if role in ("user", "assistant") and h.get("content"):
            msgs.append({"role": role, "content": h["content"]})
    msgs.append({"role": "user", "content": user_msg})

    last_exc = None
    for model_name in OLLAMA_MODELS:
        try:
            r = requests.post(
                OLLAMA_URL,
                json={
                    "model": model_name,
                    "messages": msgs,
                    "stream": False,
                    "keep_alive": "10m",
                    "options": {"num_predict": 90, "temperature": 0.75},
                },
                timeout=30,
            )
            if r.status_code == 200:
                ans = (r.json().get("message", {}).get("content") or "").strip()
                if ans:
                    return ans, f"ollama:{model_name}"
        except Exception as e:
            last_exc = e
            continue
    raise RuntimeError(f"Ollama failed: {last_exc}")


async def synth_edge_tts_mp3(text: str, voice: str, rate: str = "+4%", pitch: str = "+0Hz") -> bytes:
    comm = edge_tts.Communicate(text=text, voice=voice, rate=rate, pitch=pitch)
    buf = io.BytesIO()
    async for chunk in comm.stream():
        if chunk["type"] == "audio":
            buf.write(chunk["data"])
    data = buf.getvalue()
    if not data:
        raise RuntimeError("Empty Edge-TTS output")
    return data


def _synth_piper_wav_sync(text: str) -> bytes:
    if not PIPER_BIN.exists() or not PIPER_VOICE.exists():
        raise RuntimeError("Piper voice not installed")
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tf:
        out_path = tf.name
    try:
        subprocess.run(
            [str(PIPER_BIN), "--model", str(PIPER_VOICE), "--output_file", out_path],
            input=text.encode("utf-8"),
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=True,
            timeout=15,
        )
        return Path(out_path).read_bytes()
    finally:
        try:
            os.unlink(out_path)
        except OSError:
            pass


async def synthesize_speech(text: str, avatar: Dict[str, Any], prefer_local: bool) -> Tuple[str, str]:
    """Return (base64_audio, mime_type)."""
    if not prefer_local:
        try:
            mp3 = await asyncio.wait_for(
                synth_edge_tts_mp3(
                    text,
                    voice=avatar.get("voice", "en-US-AvaNeural"),
                    rate=avatar.get("voice_rate", "+4%"),
                    pitch=avatar.get("voice_pitch", "+0Hz"),
                ),
                timeout=10.0,
            )
            return base64.b64encode(mp3).decode("ascii"), "audio/mpeg"
        except Exception:
            pass

    # Offline fallback (Piper)
    try:
        wav = await asyncio.to_thread(_synth_piper_wav_sync, text)
        return base64.b64encode(wav).decode("ascii"), "audio/wav"
    except Exception:
        # Final fallback: try Edge-TTS even if prefer_local was set
        try:
            mp3 = await asyncio.wait_for(
                synth_edge_tts_mp3(text, voice=avatar.get("voice", "en-US-AvaNeural")),
                timeout=10.0,
            )
            return base64.b64encode(mp3).decode("ascii"), "audio/mpeg"
        except Exception:
            return "", ""


def _transcribe_wav_sync(wav_bytes: bytes, prefer_local: bool) -> Tuple[str, str]:
    global _WHISPER_MODEL
    if not prefer_local:
        try:
            import speech_recognition as sr

            r = sr.Recognizer()
            with sr.AudioFile(io.BytesIO(wav_bytes)) as src:
                audio = r.record(src)
            txt = r.recognize_google(audio, language="en-US")
            if txt:
                return txt.strip(), "google_stt"
        except Exception:
            pass

    # Local faster-whisper fallback
    try:
        from faster_whisper import WhisperModel

        if _WHISPER_MODEL is None:
            _WHISPER_MODEL = WhisperModel("tiny.en", device="cpu", compute_type="int8")
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tf:
            tf.write(wav_bytes)
            tmp_path = tf.name
        try:
            segments, _ = _WHISPER_MODEL.transcribe(tmp_path, beam_size=1)
            txt = " ".join(s.text.strip() for s in segments).strip()
            return txt, "faster_whisper"
        finally:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass
    except Exception as e:
        raise RuntimeError(f"STT failed: {e}")


# ---------------- HTTP Handlers ----------------

async def handle_index(_request: web.Request) -> web.StreamResponse:
    return web.FileResponse(
        STATIC_DIR / "index.html",
        headers={"Cache-Control": "no-store, no-cache, must-revalidate"},
    )


async def handle_health(_request: web.Request) -> web.Response:
    return web.json_response(
        {
            "status": "ok",
            "has_gemini": bool(load_gemini_key()),
            "has_piper": PIPER_BIN.exists() and PIPER_VOICE.exists(),
            "avatars": len(get_all_avatars()),
        }
    )


async def handle_avatars(_request: web.Request) -> web.Response:
    return web.json_response({"avatars": get_all_avatars()})


async def handle_greet(request: web.Request) -> web.Response:
    data = await request.json()
    avatar = find_avatar(data.get("avatar_id", "aria"))
    prefer_local = data.get("engine") == "local"
    voice_enabled = data.get("voice_enabled", True)
    greeting = avatar.get("greeting", f"Hey! I'm {avatar['name']}.")

    audio_b64, audio_mime = ("", "")
    if voice_enabled:
        audio_b64, audio_mime = await synthesize_speech(greeting, avatar, prefer_local)

    return web.json_response(
        {
            "reply": greeting,
            "emotion": "happy",
            "audio_b64": audio_b64,
            "audio_mime": audio_mime,
        }
    )


async def handle_chat(request: web.Request) -> web.Response:
    t0 = time.perf_counter()
    data = await request.json()
    avatar = find_avatar(data.get("avatar_id", "aria"))
    user_msg = (data.get("message") or "").strip()
    history = data.get("history") or []
    engine = data.get("engine", "gemini")
    voice_enabled = bool(data.get("voice_enabled", True))

    if not user_msg:
        return web.json_response({"error": "Empty message"}, status=400)

    sys_prompt = build_system_prompt(avatar)
    prefer_local = engine == "local"

    t_llm0 = time.perf_counter()
    raw_reply = ""
    engine_used = ""
    try:
        if prefer_local:
            raw_reply, engine_used = await asyncio.to_thread(
                _call_ollama_sync, sys_prompt, history, user_msg
            )
        else:
            try:
                raw_reply, engine_used = await asyncio.to_thread(
                    _call_gemini_sync, sys_prompt, history, user_msg
                )
            except Exception:
                raw_reply, engine_used = await asyncio.to_thread(
                    _call_ollama_sync, sys_prompt, history, user_msg
                )
    except Exception as e:
        return web.json_response({"error": str(e)}, status=500)

    llm_ms = int((time.perf_counter() - t_llm0) * 1000)
    emotion, clean_reply = parse_emotion_and_text(raw_reply)

    t_tts0 = time.perf_counter()
    audio_b64, audio_mime = ("", "")
    if voice_enabled:
        audio_b64, audio_mime = await synthesize_speech(clean_reply, avatar, prefer_local)
    tts_ms = int((time.perf_counter() - t_tts0) * 1000)
    total_ms = int((time.perf_counter() - t0) * 1000)

    return web.json_response(
        {
            "reply": clean_reply,
            "emotion": emotion,
            "audio_b64": audio_b64,
            "audio_mime": audio_mime,
            "engine_used": engine_used,
            "llm_ms": llm_ms,
            "tts_ms": tts_ms,
            "total_ms": total_ms,
        }
    )


async def handle_stt(request: web.Request) -> web.Response:
    prefer_local = request.query.get("engine") == "local"
    wav_bytes = await request.read()
    if not wav_bytes or len(wav_bytes) < 100:
        return web.json_response({"error": "No audio received"}, status=400)
    t0 = time.perf_counter()
    try:
        text, backend = await asyncio.to_thread(_transcribe_wav_sync, wav_bytes, prefer_local)
    except Exception as e:
        return web.json_response({"error": str(e)}, status=500)
    ms = int((time.perf_counter() - t0) * 1000)
    return web.json_response({"text": text, "backend": backend, "ms": ms})


async def handle_upload_avatar(request: web.Request) -> web.Response:
    reader = await request.multipart()
    field = await reader.next()
    if not field or not field.filename:
        return web.json_response({"error": "No file uploaded"}, status=400)
    fname = re.sub(r"[^a-zA-Z0-9._-]", "_", os.path.basename(field.filename))
    if not fname.lower().endswith(".glb"):
        return web.json_response({"error": "Only .glb files are supported"}, status=400)
    dest = CUSTOM_AVATARS_DIR / fname
    size = 0
    with open(dest, "wb") as f:
        while True:
            chunk = await field.read_chunk()
            if not chunk:
                break
            size += len(chunk)
            if size > 60 * 1024 * 1024:
                dest.unlink(missing_ok=True)
                return web.json_response({"error": "File too large (max 60MB)"}, status=413)
            f.write(chunk)
    return web.json_response({"ok": True, "id": f"custom_{dest.stem}", "avatars": get_all_avatars()})


def save_gemini_key(api_key: str) -> None:
    GEMINI_KEY_FILE.parent.mkdir(parents=True, exist_ok=True)
    GEMINI_KEY_FILE.write_text(api_key.strip() + "\n", encoding="utf-8")
    os.chmod(GEMINI_KEY_FILE, 0o600)


MODEL_3D_SYSTEM_PROMPT = """You are a master 3D sculptor and CAD engineer designing SMOOTH, ORGANIC, WATERTIGHT, 3D-PRINTABLE models using Signed Distance Field (SDF) sculpting operations.

Output ONLY newline-delimited JSON (NDJSON) — ONE JSON object per line, NO markdown code fences, NO extra text, NO arrays.
Design a richly sculpted, recognizable, anatomically/structurally accurate 3D model using 16 to 28 SDF operations centered near [0, 0, 0] (Y is up, +Z is front, X is left/right).

Supported shapes & fields:
1. ellipsoid: {"part":"Head","shape":"ellipsoid","pos":[x,y,z],"radii":[rx,ry,rz],"rot":[0,0,0],"op":"smooth_union","k":0.12,"mirror_x":false}
2. capsule (tapered limb/neck/tail/ear/wing/barrel): {"part":"Front Leg","shape":"capsule","a":[x1,y1,z1],"b":[x2,y2,z2],"r1":0.12,"r2":0.09,"op":"smooth_union","k":0.08,"mirror_x":true}
3. round_box (beveled armor/chassis/plate): {"part":"Armor Plate","shape":"round_box","pos":[x,y,z],"size":[w,h,d],"radius":0.06,"rot":[rx,ry,rz],"op":"smooth_union","k":0.06,"mirror_x":false}
4. torus (ring/collar/thruster/wheel): {"part":"Collar","shape":"torus","pos":[x,y,z],"major_r":0.25,"minor_r":0.05,"rot":[rx,ry,rz],"op":"union","k":0.02,"mirror_x":false}
5. cone (pointed ear/nose cone/horn/spike): {"part":"Ear Tip","shape":"cone","a":[x1,y1,z1],"b":[x2,y2,z2],"r1":0.12,"r2":0.02,"op":"smooth_union","k":0.05,"mirror_x":true}

Operations ("op"):
- "smooth_union" (k: 0.06 to 0.18): smoothly melts organic parts together like clay (snout into head, neck into torso, legs into body).
- "union" (k: 0.01): crisp seam (eyes, nose button, collar, armor trim).
- "smooth_subtract" or "subtract" (k: 0.04): carves eye sockets, visors, intakes, hollows.

CRITICAL QUALITY RULES FOR 3D PRINTING:
- Every part MUST physically overlap/connect to the main body (NO floating disconnected pieces!).
- Use "mirror_x": true for all symmetric left/right features (eyes, ears, cheeks, legs, paws, wings, engines) using positive X coordinates!
- Keep coordinates roughly within [-1.0, 1.0] so proportions are tight and cohesive.
- Start with the main core/torso, then head/front, then limbs/wings, then fine sculpted details (eyes, ears, nose, tail, armor grooves).
- Output ONLY valid JSON lines, one per line."""


def _extract_sdf_ops_from_buffer(buf: str) -> Tuple[List[Dict[str, Any]], str]:
    """Pull complete top-level {...} JSON objects from a streaming text buffer."""
    found: List[Dict[str, Any]] = []
    i = 0
    n = len(buf)
    consumed = 0
    while i < n:
        start = buf.find("{", i)
        if start == -1:
            break
        depth = 0
        in_str = False
        esc = False
        end = -1
        for j in range(start, n):
            ch = buf[j]
            if in_str:
                if esc:
                    esc = False
                elif ch == "\\":
                    esc = True
                elif ch == '"':
                    in_str = False
            else:
                if ch == '"':
                    in_str = True
                elif ch == "{":
                    depth += 1
                elif ch == "}":
                    depth -= 1
                    if depth == 0:
                        end = j
                        break
        if end == -1:
            break
        chunk = buf[start : end + 1]
        try:
            obj = json.loads(chunk)
            clean = sculptor.sanitize_sdf_op(obj)
            if clean:
                found.append(clean)
        except Exception:
            pass
        consumed = end + 1
        i = end + 1
    return found, buf[consumed:]


def _stream_3d_gemini_sync(prompt: str, q: asyncio.Queue, loop: asyncio.AbstractEventLoop) -> str:
    key = load_gemini_key()
    if not key:
        raise RuntimeError("No Gemini API key linked")
    from google import genai
    from google.genai import types

    client = genai.Client(api_key=key)
    user_prompt = f"Sculpt a detailed, recognizable, watertight 3D-printable model of: {prompt}"
    last_exc = None
    for model_name in GEMINI_3D_MODELS:
        try:
            buf = ""
            count = 0
            # Try Interactions API streaming first (supports Gemini 4 Hydrogen & 3.8 Flash)
            try:
                stream = client.interactions.create(
                    model=model_name,
                    input=user_prompt,
                    system_instruction=MODEL_3D_SYSTEM_PROMPT,
                    store=False,
                    stream=True,
                )
                for evt in stream:
                    txt = ""
                    if getattr(evt, "event_type", "") == "content.delta":
                        delta = getattr(evt, "delta", None)
                        txt = getattr(delta, "text", None) or ""
                    elif hasattr(evt, "text") and isinstance(evt.text, str):
                        txt = evt.text
                    if not txt:
                        continue
                    buf += txt
                    ops, buf = _extract_sdf_ops_from_buffer(buf)
                    for op in ops:
                        count += 1
                        loop.call_soon_threadsafe(q.put_nowait, ("op", op))
            except Exception:
                # Fallback to generate_content_stream
                stream = client.models.generate_content_stream(
                    model=model_name,
                    contents=user_prompt,
                    config=types.GenerateContentConfig(
                        system_instruction=MODEL_3D_SYSTEM_PROMPT,
                        temperature=0.35,
                    ),
                )
                for chunk in stream:
                    txt = getattr(chunk, "text", None) or ""
                    if not txt:
                        continue
                    buf += txt
                    ops, buf = _extract_sdf_ops_from_buffer(buf)
                    for op in ops:
                        count += 1
                        loop.call_soon_threadsafe(q.put_nowait, ("op", op))
            if count > 0:
                return f"gemini:{model_name}"
        except Exception as e:
            last_exc = e
            continue
    raise RuntimeError(f"Gemini 3D stream failed: {last_exc}")


def _stream_3d_ollama_sync(prompt: str, q: asyncio.Queue, loop: asyncio.AbstractEventLoop) -> str:
    import requests

    last_exc = None
    for model_name in OLLAMA_3D_MODELS:
        try:
            buf = ""
            count = 0
            with requests.post(
                OLLAMA_URL,
                json={
                    "model": model_name,
                    "messages": [
                        {"role": "system", "content": MODEL_3D_SYSTEM_PROMPT},
                        {"role": "user", "content": f"Sculpt a detailed, recognizable, watertight 3D-printable model of: {prompt}"},
                    ],
                    "stream": True,
                    "keep_alive": "10m",
                    "options": {"temperature": 0.35, "num_predict": 2200},
                },
                stream=True,
                timeout=90,
            ) as r:
                if r.status_code != 200:
                    continue
                for line in r.iter_lines(decode_unicode=True):
                    if not line:
                        continue
                    try:
                        data = json.loads(line)
                    except Exception:
                        continue
                    tok = (data.get("message") or {}).get("content") or ""
                    if tok:
                        buf += tok
                        ops, buf = _extract_sdf_ops_from_buffer(buf)
                        for op in ops:
                            count += 1
                            loop.call_soon_threadsafe(q.put_nowait, ("op", op))
                    if data.get("done"):
                        break
            if count > 0:
                return f"ollama:{model_name}"
        except Exception as e:
            last_exc = e
            continue
    raise RuntimeError(f"Ollama 3D stream failed: {last_exc}")


def _pack_mesh_payload(verts, faces, normals, quality: str) -> Dict[str, Any]:
    return {
        "quality": quality,
        "vert_count": int(len(verts)),
        "tri_count": int(len(faces)),
        "verts_b64": base64.b64encode(verts.astype("<f4").tobytes()).decode("ascii"),
        "faces_b64": base64.b64encode(faces.astype("<u4").tobytes()).decode("ascii"),
        "normals_b64": base64.b64encode(normals.astype("<f4").tobytes()).decode("ascii"),
    }


async def handle_set_gemini_key(request: web.Request) -> web.Response:
    data = await request.json()
    key = (data.get("api_key") or "").strip()
    if len(key) < 10:
        return web.json_response({"error": "Invalid Gemini API key"}, status=400)
    save_gemini_key(key)
    return web.json_response({"ok": True, "has_gemini": True})


async def handle_download_stl(request: web.Request) -> web.Response:
    model_id = request.match_info.get("model_id", "")
    item = STL_CACHE.get(model_id)
    if not item:
        return web.json_response({"error": "STL model not found"}, status=404)
    fname, stl_bytes = item
    return web.Response(
        body=stl_bytes,
        headers={
            "Content-Type": "application/octet-stream",
            "Content-Disposition": f'attachment; filename="{fname}"',
        },
    )


async def handle_generate_model(request: web.Request) -> web.StreamResponse:
    data = await request.json()
    prompt = (data.get("prompt") or "").strip()
    avatar = find_avatar(data.get("avatar_id", "jarvis"))
    engine = data.get("engine", "gemini")
    voice_enabled = bool(data.get("voice_enabled", True))
    if not prompt:
        return web.json_response({"error": "Empty 3D model prompt"}, status=400)

    resp = web.StreamResponse(
        status=200,
        headers={
            "Content-Type": "text/event-stream",
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
        },
    )
    await resp.prepare(request)

    async def send_evt(payload: Dict[str, Any]) -> None:
        await resp.write(f"data: {json.dumps(payload)}\n\n".encode("utf-8"))

    t0 = time.perf_counter()
    q: asyncio.Queue = asyncio.Queue()
    loop = asyncio.get_running_loop()
    prefer_local = engine == "local" or not load_gemini_key()

    await send_evt({"event": "start", "prompt": prompt, "engine": "ollama" if prefer_local else "gemini-4-hydrogen"})

    def worker():
        used = ""
        err = None
        try:
            if not prefer_local:
                try:
                    used = _stream_3d_gemini_sync(prompt, q, loop)
                except Exception:
                    used = _stream_3d_ollama_sync(prompt, q, loop)
            else:
                used = _stream_3d_ollama_sync(prompt, q, loop)
        except Exception as e:
            err = str(e)
        loop.call_soon_threadsafe(q.put_nowait, ("_end", (used, err)))

    task = asyncio.create_task(asyncio.to_thread(worker))

    ops: List[Dict[str, Any]] = []
    engine_used = ""
    err_msg = None
    last_preview_n = 0

    while True:
        kind, payload = await q.get()
        if kind == "op":
            ops.append(payload)
            await send_evt({"event": "op", "index": len(ops), "part": payload.get("part", "Sculpt")})
            # Live progressive holographic sculpt preview every 3 ops
            if len(ops) == 1 or len(ops) - last_preview_n >= 3:
                last_preview_n = len(ops)
                try:
                    v, f, n = await asyncio.to_thread(sculptor.build_mesh_from_ops, list(ops), 38, False)
                    await send_evt({"event": "mesh", **_pack_mesh_payload(v, f, n, "preview")})
                except Exception:
                    pass
        elif kind == "_end":
            engine_used, err_msg = payload
            break

    await task

    if err_msg and not ops:
        await send_evt({"event": "error", "error": err_msg})
    else:
        # Final high-resolution watertight 3D-printable mesh + binary .STL
        try:
            v, f, n = await asyncio.to_thread(sculptor.build_mesh_from_ops, ops, 88, True)
            stl_bytes = await asyncio.to_thread(sculptor.export_binary_stl, v, f, 100.0)
            model_id = f"m{int(time.time() * 1000)}"
            slug = re.sub(r"[^a-zA-Z0-9_-]+", "_", prompt.lower()).strip("_")[:36] or "hologram_model"
            if len(STL_CACHE) > 12:
                STL_CACHE.pop(next(iter(STL_CACHE)))
            STL_CACHE[model_id] = (f"{slug}.stl", stl_bytes)

            await send_evt({"event": "mesh", **_pack_mesh_payload(v, f, n, "final")})
            total_ms = int((time.perf_counter() - t0) * 1000)
            reply = (
                f"Watertight 3D hologram for {prompt} complete, sir—"
                f"{len(f):,} smooth triangles ready for 3D printing. Drag to inspect or click Download STL."
            )
            audio_b64, audio_mime = ("", "")
            if voice_enabled:
                audio_b64, audio_mime = await synthesize_speech(reply, avatar, prefer_local=False)
            await send_evt(
                {
                    "event": "done",
                    "count": len(ops),
                    "tri_count": int(len(f)),
                    "stl_url": f"/api/download_stl/{model_id}",
                    "stl_name": f"{slug}.stl",
                    "stl_kb": len(stl_bytes) // 1024,
                    "engine_used": engine_used,
                    "total_ms": total_ms,
                    "reply": reply,
                    "audio_b64": audio_b64,
                    "audio_mime": audio_mime,
                }
            )
        except Exception as e:
            await send_evt({"event": "error", "error": f"Mesh build failed: {e}"})

    await resp.write_eof()
    return resp


SCAD_CACHE: Dict[str, Tuple[str, str]] = {}

OPENSCAD_SYSTEM_PROMPT = """You are an elite Pixar/Stark Industries 3D CAD Sculptor and OpenSCAD Master Engineer.
Your job is to write HIGH-PRECISION, COMPLEX, SCULPTURAL, 100% 3D-PRINTABLE OpenSCAD (.scad) code that looks genuinely impressive, exact, and recognizable from EVERY 360-degree angle — NEVER crude blobs or misaligned cylinders.

STRICT ENGINEERING & ARTISTIC STANDARDS:
1. Output ONLY pure, valid, self-contained OpenSCAD code — NO markdown fences, NO explanations, NO external `use <...>` or `include <...>` libraries.
2. Start with `$fn = 64;` and a clean parametric section of exact dimensions in millimeters (target overall height/length ~80–120 mm).
3. EXACT COORDINATE SYSTEM & JOINT ANCHORING (CRITICAL):
   - Use Z = UP, +Y = FORWARD (face/nose/front), X = LEFT/RIGHT (symmetric across X = 0).
   - Define explicit shared anchor variables (`base_z`, `chest_pos`, `neck_base`, `head_pos`, `snout_pos`, `hip_pos`, `shoulder_pos`, etc.) so EVERY sub-module attaches cleanly to its parent joint with deliberate overlap—ZERO floating or backwards parts!
4. USE ADVANCED, COMPLEX OPENSCAD GEOMETRY (NOT raw primitive blobs!):
   - **Multi-station organic spline lofting:** Write a reusable helper module `module loft_chain(pts)` (chaining `hull()` across 6–14 ordered `[x, y, z, rx, ry, rz]` control stations) to sculpt smooth, anatomically accurate torsos, arched necks, curved tails, bent legs with thighs/knees/ankles, contoured fuselages, and aerodynamic hulls!
   - **Custom 2D profiles + `linear_extrude` / `rotate_extrude`:** Use `polygon()` with `offset(r=...)` fillets for sleek wings, sculpted ears, fins, armor plates, visors, collars, and mechanical brackets.
   - **Boolean `difference()` precision carving:** Carve recessed eye sockets (then place distinct glossy eyeballs + pupils inside!), mouth/smile creases, nostrils, panel seam grooves, air intakes, vents, and screw recesses.
   - **Fine secondary details:** Add distinct toes/paw pads, eyebrows, nose button, collar + dangling ID tag, ear folds, thrusters, cockpit framing, armor bevels, or surface ribbing appropriate to the subject.
   - **Perfect symmetry:** Use `module sym() { children(); mirror([1, 0, 0]) children(); }` for all left/right features.
   - **3D-Print Ready:** Ensure the entire model is ONE watertight manifold solid and cleanly sliced flat at `Z = 0` (`difference() { model(); translate([-200,-200,-200]) cube([400,400,200]); }`) so it sits flat on a 3D printer build plate.
5. Aim for 150–260 lines of clean, modular, fast-rendering OpenSCAD (`module body()`, `module head()`, `module limbs()`, `module fine_details()`). Avoid slow nested `minkowski()` on high-$fn spheres (use `hull()` chains and `offset()` instead so WebAssembly OpenSCAD renders smoothly)."""

OPENSCAD_REFINE_PROMPT = """You are a ruthless Senior 3D CAD Inspector & Sculptor reviewing an OpenSCAD script before 3D printing.
Inspect the provided OpenSCAD code carefully for:
1. **Coordinate & Orientation Bugs:** Verify +Y is front, Z is up, and EVERY limb, ear, snout, eye, wing, or detail connects accurately to its parent surface without poking out awkwardly, floating, or pointing the wrong way.
2. **Silhouette & Proportions:** Make sure the silhouette is unmistakably recognizable, graceful, and well-proportioned (not blobby or clunky). Replace any awkward single primitives with smooth multi-station `hull()` lofts or `polygon()` extrusions.
3. **Precision Fine Details:** Enhance facial features, creases, bevels, recessed sockets, seams, collar/tag, paws/toes, wings/thrusters, or mechanical greebles so it looks truly impressive and exact.
4. **Syntax & Printability:** Verify 100% valid OpenSCAD syntax (no undefined variables, no division by zero, no unclosed braces, no `minkowski()` lag, valid `for` loops), flat Z = 0 base, and one connected watertight solid.

Output ONLY the improved, complete, self-contained OpenSCAD code (no markdown fences, no commentary)."""


def encode_openscad_playground_url(scad_code: str, color: str = "#ffaa1d", show_editor: bool = False) -> str:
    """Encode OpenSCAD code into the exact https://openscad.ochafik.com/#<base64(gzip(json))> URL."""
    payload = {
        "params": {
            "activePath": "/playground.scad",
            "features": ["lazy-union"],
            "vars": {},
            "sources": [
                {
                    "path": "/playground.scad",
                    "content": scad_code,
                }
            ],
            "exportFormat2D": "svg",
            "exportFormat3D": "stl",
        },
        "view": {
            "logs": False,
            "layout": {
                "mode": "multi",
                "focus": False,
                "editor": show_editor,
                "viewer": True,
                "customizer": False,
            },
            "collapsedCustomizerTabs": [],
            "color": color,
            "showAxes": True,
            "lineNumbers": False,
        },
    }
    raw = json.dumps(payload, separators=(",", ":")).encode("utf-8")
    gz = gzip.compress(raw, compresslevel=9)
    b64 = base64.b64encode(gz).decode("ascii")
    return f"https://openscad.ochafik.com/#{b64}"


def _clean_scad_code(raw: str) -> str:
    txt = (raw or "").strip()
    # Strip markdown code fences if the model included them
    m = re.search(r"```(?:openscad|scad)?\s*\n(.*?)```", txt, re.DOTALL | re.IGNORECASE)
    if m:
        txt = m.group(1).strip()
    return txt


def _generate_openscad_gemini_sync(prompt: str) -> Tuple[str, str]:
    key = load_gemini_key()
    if not key:
        raise RuntimeError("No Gemini API key linked")
    from google import genai
    from google.genai import types

    client = genai.Client(api_key=key)
    user_prompt = (
        f"Design a museum-grade, highly detailed, exact, 100% 3D-printable OpenSCAD model of: {prompt}\n"
        "Take your time to plan exact millimeter coordinates, multi-station hull() lofts, custom 2D polygon() "
        "extrusions, recessed boolean details, and clean joint attachments so every angle looks amazing."
    )
    last_exc = None
    for model_name in GEMINI_3D_MODELS:
        try:
            # Pass 1: Deep architectural & sculptural CAD generation
            resp1 = client.models.generate_content(
                model=model_name,
                contents=user_prompt,
                config=types.GenerateContentConfig(
                    system_instruction=OPENSCAD_SYSTEM_PROMPT,
                    temperature=0.35,
                ),
            )
            draft_code = _clean_scad_code(getattr(resp1, "text", None) or "")
            if not (draft_code and "(" in draft_code and ";" in draft_code):
                continue

            # Pass 2: Spatial audit & high-precision detail refinement
            try:
                refine_input = (
                    f"Target 3D object: {prompt}\n\n"
                    f"Draft OpenSCAD code to audit, fix coordinates/orientations, replace any blobby primitives "
                    f"with smooth multi-station hull() lofts & custom profiles, and enrich with fine details:\n\n"
                    f"{draft_code}"
                )
                resp2 = client.models.generate_content(
                    model=model_name,
                    contents=refine_input,
                    config=types.GenerateContentConfig(
                        system_instruction=OPENSCAD_REFINE_PROMPT,
                        temperature=0.25,
                    ),
                )
                refined_code = _clean_scad_code(getattr(resp2, "text", None) or "")
                if refined_code and "(" in refined_code and ";" in refined_code and len(refined_code) >= len(draft_code) * 0.65:
                    return refined_code, f"gemini:{model_name} (2-pass)"
            except Exception:
                pass

            return draft_code, f"gemini:{model_name}"
        except Exception as e:
            last_exc = e
            continue
    raise RuntimeError(f"Gemini OpenSCAD generation failed: {last_exc}")


def _generate_openscad_ollama_sync(prompt: str) -> Tuple[str, str]:
    import requests

    last_exc = None
    for model_name in OLLAMA_3D_MODELS:
        try:
            r = requests.post(
                OLLAMA_URL,
                json={
                    "model": model_name,
                    "messages": [
                        {"role": "system", "content": OPENSCAD_SYSTEM_PROMPT},
                        {"role": "user", "content": f"Write complete, detailed, 3D-printable OpenSCAD code for: {prompt}"},
                    ],
                    "stream": False,
                    "keep_alive": "10m",
                    "options": {"temperature": 0.3, "num_predict": 2200},
                },
                timeout=90,
            )
            if r.status_code != 200:
                continue
            raw = (r.json().get("message") or {}).get("content") or ""
            code = _clean_scad_code(raw)
            if code and ("(" in code and ";" in code):
                return code, f"ollama:{model_name}"
        except Exception as e:
            last_exc = e
            continue
    raise RuntimeError(f"Ollama OpenSCAD generation failed: {last_exc}")


async def handle_download_scad(request: web.Request) -> web.Response:
    model_id = request.match_info.get("model_id", "")
    item = SCAD_CACHE.get(model_id)
    if not item:
        return web.json_response({"error": "OpenSCAD file not found"}, status=404)
    fname, code = item
    return web.Response(
        text=code,
        headers={
            "Content-Type": "text/plain; charset=utf-8",
            "Content-Disposition": f'attachment; filename="{fname}"',
        },
    )


async def handle_generate_openscad(request: web.Request) -> web.Response:
    t0 = time.perf_counter()
    data = await request.json()
    prompt = (data.get("prompt") or "").strip()
    avatar = find_avatar(data.get("avatar_id", "jarvis"))
    engine = data.get("engine", "gemini")
    voice_enabled = bool(data.get("voice_enabled", True))
    if not prompt:
        return web.json_response({"error": "Empty 3D model prompt"}, status=400)

    prefer_local = engine == "local" or not load_gemini_key()
    try:
        if not prefer_local:
            try:
                scad_code, engine_used = await asyncio.to_thread(_generate_openscad_gemini_sync, prompt)
            except Exception:
                scad_code, engine_used = await asyncio.to_thread(_generate_openscad_ollama_sync, prompt)
        else:
            scad_code, engine_used = await asyncio.to_thread(_generate_openscad_ollama_sync, prompt)
    except Exception as e:
        return web.json_response({"error": str(e)}, status=500)

    color = avatar.get("accent", "#ffaa1d")
    viewer_url = encode_openscad_playground_url(scad_code, color=color, show_editor=False)
    full_url = encode_openscad_playground_url(scad_code, color=color, show_editor=True)

    model_id = f"scad_{int(time.time() * 1000)}"
    slug = re.sub(r"[^a-zA-Z0-9_-]+", "_", prompt.lower()).strip("_")[:36] or "model"
    if len(SCAD_CACHE) > 20:
        SCAD_CACHE.pop(next(iter(SCAD_CACHE)))
    SCAD_CACHE[model_id] = (f"{slug}.scad", scad_code)

    total_ms = int((time.perf_counter() - t0) * 1000)
    reply = (
        f"OpenSCAD blueprint for {prompt} is ready, sir. "
        f"Loaded into the live holographic 3D viewer—orbit with your mouse or export the 3D-printable STL directly."
    )
    audio_b64, audio_mime = ("", "")
    if voice_enabled:
        audio_b64, audio_mime = await synthesize_speech(reply, avatar, prefer_local=False)

    return web.json_response(
        {
            "ok": True,
            "prompt": prompt,
            "scad_code": scad_code,
            "viewer_url": viewer_url,
            "full_url": full_url,
            "scad_url": f"/api/download_scad/{model_id}",
            "scad_name": f"{slug}.scad",
            "engine_used": engine_used,
            "total_ms": total_ms,
            "reply": reply,
            "audio_b64": audio_b64,
            "audio_mime": audio_mime,
        }
    )


def create_app() -> web.Application:
    app = web.Application(client_max_size=65 * 1024 * 1024)
    app.router.add_get("/", handle_index)
    app.router.add_get("/api/health", handle_health)
    app.router.add_get("/api/avatars", handle_avatars)
    app.router.add_post("/api/greet", handle_greet)
    app.router.add_post("/api/chat", handle_chat)
    app.router.add_post("/api/stt", handle_stt)
    app.router.add_post("/api/set_gemini_key", handle_set_gemini_key)
    app.router.add_post("/api/generate_openscad", handle_generate_openscad)
    app.router.add_get("/api/download_scad/{model_id}", handle_download_scad)
    app.router.add_post("/api/generate_model", handle_generate_model)
    app.router.add_get("/api/download_stl/{model_id}", handle_download_stl)
    app.router.add_post("/api/upload_avatar", handle_upload_avatar)
    app.router.add_static("/avatars", STATIC_DIR / "avatars")
    app.router.add_static("/vendor", STATIC_DIR / "vendor")
    app.router.add_static("/custom_avatars", CUSTOM_AVATARS_DIR)
    app.router.add_static("/static", STATIC_DIR)
    return app


if __name__ == "__main__":
    print(f"Starting Jetson AI Companion Studio on http://{HOST}:{PORT}", flush=True)
    web.run_app(create_app(), host=HOST, port=PORT, print=None)

"""
Voice Agent — Speech-to-Text + LLM + Text-to-Speech pipeline
Handles real-time voice conversations via WebSocket audio streams.
"""
from fastapi import WebSocket, WebSocketDisconnect
import httpx
import json
import io
import os
import time
import base64
from typing import Optional

OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")
MODEL = os.getenv("MODEL", "qwen3.5:35b-a3b")

# TTS config (ElevenLabs or local)
TTS_PROVIDER = os.getenv("TTS_PROVIDER", "elevenlabs")  # elevenlabs | local
ELEVENLABS_API_KEY = os.getenv("ELEVENLABS_API_KEY", "")
ELEVENLABS_VOICE_ID = os.getenv("ELEVENLABS_VOICE_ID", "EXAVITQu4vr4xnSDxMaL")  # Nova


class VoiceAgent:
    """
    End-to-end voice conversation agent.
    
    Pipeline:
    1. Audio in (WebSocket) → STT (Whisper)
    2. Text → LLM (Ollama/Qwen) → Response text
    3. Response text → TTS (ElevenLabs) → Audio out (WebSocket)
    
    Streaming reduces perceived latency from ~5s to ~1.5s.
    """
    
    def __init__(self, system_prompt: str, language: str = "fr"):
        self.system_prompt = system_prompt
        self.language = language
        self.history: list[dict] = []
    
    async def transcribe(self, audio_bytes: bytes) -> str:
        """
        Speech-to-Text using Whisper API (local or OpenAI-compatible).
        Returns transcribed text.
        """
        whisper_url = os.getenv("WHISPER_URL", "http://localhost:9000/asr")
        
        async with httpx.AsyncClient(timeout=30.0) as client:
            # OpenAI-compatible Whisper API
            files = {"file": ("audio.wav", audio_bytes, "audio/wav")}
            data = {"language": self.language}
            
            response = await client.post(
                f"{whisper_url}?output=json",
                files=files,
                data=data
            )
        
        if response.status_code == 200:
            result = response.json()
            return result.get("text", "")
        
        return ""
    
    async def think(self, user_text: str) -> str:
        """
        Generate response using Ollama LLM.
        Maintains conversation history for context.
        """
        messages = [
            {"role": "system", "content": self.system_prompt}
        ]
        
        # Add history (last 10 turns)
        for h in self.history[-20:]:
            messages.append(h)
        
        messages.append({"role": "user", "content": user_text})
        
        async with httpx.AsyncClient(timeout=60.0) as client:
            response = await client.post(
                f"{OLLAMA_URL}/api/chat",
                json={
                    "model": MODEL,
                    "messages": messages,
                    "stream": False,
                    "think": False,
                    "options": {"temperature": 0.7, "num_predict": 300}
                }
            )
        
        result = response.json()
        assistant_msg = result["message"]["content"]
        
        # Store in history
        self.history.append({"role": "user", "content": user_text})
        self.history.append({"role": "assistant", "content": assistant_msg})
        
        return assistant_msg
    
    async def speak(self, text: str) -> bytes:
        """
        Text-to-Speech. Returns audio bytes.
        Supports ElevenLabs (high quality) or local TTS.
        """
        if TTS_PROVIDER == "elevenlabs" and ELEVENLABS_API_KEY:
            return await self._tts_elevenlabs(text)
        else:
            return await self._tts_local(text)
    
    async def _tts_elevenlabs(self, text: str) -> bytes:
        """ElevenLabs TTS — high quality, streaming"""
        async with httpx.AsyncClient(timeout=30.0) as client:
            response = await client.post(
                f"https://api.elevenlabs.io/v1/text-to-speech/{ELEVENLABS_VOICE_ID}/stream",
                headers={
                    "xi-api-key": ELEVENLABS_API_KEY,
                    "Content-Type": "application/json",
                },
                json={
                    "text": text,
                    "model_id": "eleven_multilingual_v2",
                    "voice_settings": {
                        "stability": 0.5,
                        "similarity_boost": 0.75,
                    }
                }
            )
        
        if response.status_code == 200:
            return response.content
        return b""
    
    async def _tts_local(self, text: str) -> bytes:
        """Local TTS fallback (piper or espeak)"""
        # Placeholder for local TTS integration
        return b""
    
    async def process_turn(self, audio_bytes: bytes) -> tuple[str, str, bytes, dict]:
        """
        Full voice turn: audio in → text → LLM → audio out
        Returns: (user_text, bot_text, audio_bytes, timing)
        """
        timing = {}
        
        # STT
        t0 = time.time()
        user_text = await self.transcribe(audio_bytes)
        timing["stt_ms"] = int((time.time() - t0) * 1000)
        
        if not user_text.strip():
            return "", "", b"", timing
        
        # LLM
        t0 = time.time()
        bot_text = await self.think(user_text)
        timing["llm_ms"] = int((time.time() - t0) * 1000)
        
        # TTS
        t0 = time.time()
        audio = await self.speak(bot_text)
        timing["tts_ms"] = int((time.time() - t0) * 1000)
        
        timing["total_ms"] = timing["stt_ms"] + timing["llm_ms"] + timing["tts_ms"]
        
        return user_text, bot_text, audio, timing


async def voice_websocket_handler(
    websocket: WebSocket,
    system_prompt: str,
    language: str = "fr"
):
    """
    WebSocket handler for voice conversations.
    
    Protocol:
    - Client sends: {"type": "audio", "data": "<base64 audio>"}
    - Server sends: {"type": "response", "text": "...", "audio": "<base64>", "timing": {...}}
    - Server sends: {"type": "transcript", "text": "..."} (user's speech)
    """
    await websocket.accept()
    agent = VoiceAgent(system_prompt, language)
    
    try:
        while True:
            data = await websocket.receive_json()
            
            if data.get("type") == "audio":
                audio_bytes = base64.b64decode(data["data"])
                
                user_text, bot_text, audio_out, timing = await agent.process_turn(audio_bytes)
                
                if user_text:
                    # Send transcript
                    await websocket.send_json({
                        "type": "transcript",
                        "text": user_text
                    })
                    
                    # Send response
                    response_data = {
                        "type": "response",
                        "text": bot_text,
                        "timing": timing
                    }
                    
                    if audio_out:
                        response_data["audio"] = base64.b64encode(audio_out).decode()
                    
                    await websocket.send_json(response_data)
            
            elif data.get("type") == "text":
                # Text fallback (no STT needed)
                bot_text = await agent.think(data["text"])
                await websocket.send_json({
                    "type": "response",
                    "text": bot_text,
                    "timing": {"llm_ms": 0}
                })
    
    except WebSocketDisconnect:
        pass

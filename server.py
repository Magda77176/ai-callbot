"""
AI Callbot Server — FastAPI + Ollama (Qwen) + WebSocket streaming
Zero-cost voice/chat agent for businesses
"""
from fastapi import FastAPI, WebSocket, WebSocketDisconnect, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import HTMLResponse, JSONResponse
from pydantic import BaseModel
from typing import Optional
import httpx
import json
import time
import uuid
import os

app = FastAPI(title="AI Callbot", version="1.0.0")

# --- Config ---
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")
MODEL = os.getenv("MODEL", "qwen3.5:35b-a3b")
TTS_ENABLED = os.getenv("TTS_ENABLED", "false").lower() == "true"

# --- In-memory session store ---
sessions: dict[str, list[dict]] = {}

# --- System prompts per client ---
client_configs: dict[str, dict] = {}


class ClientConfig(BaseModel):
    """Configuration for a client's chatbot"""
    client_id: str
    business_name: str
    system_prompt: str
    greeting: str = "Bonjour ! Comment puis-je vous aider ?"
    language: str = "fr"
    max_turns: int = 20
    temperature: float = 0.7


class ChatMessage(BaseModel):
    """Incoming chat message"""
    session_id: Optional[str] = None
    client_id: str
    message: str


class ChatResponse(BaseModel):
    """Chat response"""
    session_id: str
    response: str
    tokens_used: int
    latency_ms: int


# --- Client Management ---

@app.post("/clients")
async def register_client(config: ClientConfig):
    """Register a new client chatbot configuration"""
    client_configs[config.client_id] = config.model_dump()
    return {"status": "ok", "client_id": config.client_id}


@app.get("/clients/{client_id}")
async def get_client(client_id: str):
    """Get client configuration"""
    if client_id not in client_configs:
        raise HTTPException(404, "Client not found")
    return client_configs[client_id]


@app.get("/clients")
async def list_clients():
    """List all registered clients"""
    return {"clients": list(client_configs.keys())}


# --- Chat API (REST) ---

@app.post("/chat", response_model=ChatResponse)
async def chat(msg: ChatMessage):
    """
    Send a message and get a response.
    Creates a new session if session_id is not provided.
    """
    if msg.client_id not in client_configs:
        raise HTTPException(404, f"Client '{msg.client_id}' not registered")
    
    config = client_configs[msg.client_id]
    
    # Session management
    if not msg.session_id:
        msg.session_id = str(uuid.uuid4())
        sessions[msg.session_id] = []
    
    if msg.session_id not in sessions:
        sessions[msg.session_id] = []
    
    history = sessions[msg.session_id]
    
    # Build messages for Ollama
    messages = [
        {"role": "system", "content": config["system_prompt"]}
    ]
    
    # Add conversation history (last N turns)
    max_history = config.get("max_turns", 20) * 2
    for h in history[-max_history:]:
        messages.append(h)
    
    # Add current message
    messages.append({"role": "user", "content": msg.message})
    
    # Call Ollama
    start = time.time()
    
    async with httpx.AsyncClient(timeout=60.0) as client:
        response = await client.post(
            f"{OLLAMA_URL}/api/chat",
            json={
                "model": MODEL,
                "messages": messages,
                "stream": False,
                "think": False,
                "options": {
                    "temperature": config.get("temperature", 0.7),
                    "num_predict": 500,
                }
            }
        )
    
    latency = int((time.time() - start) * 1000)
    
    if response.status_code != 200:
        raise HTTPException(502, f"Ollama error: {response.text}")
    
    result = response.json()
    assistant_msg = result["message"]["content"]
    tokens = result.get("eval_count", 0)
    
    # Store in history
    history.append({"role": "user", "content": msg.message})
    history.append({"role": "assistant", "content": assistant_msg})
    
    return ChatResponse(
        session_id=msg.session_id,
        response=assistant_msg,
        tokens_used=tokens,
        latency_ms=latency
    )


# --- WebSocket (streaming) ---

@app.websocket("/ws/{client_id}")
async def websocket_chat(websocket: WebSocket, client_id: str):
    """
    WebSocket endpoint for streaming chat.
    Reduces perceived latency from ~5s to ~1.5s.
    """
    await websocket.accept()
    
    if client_id not in client_configs:
        await websocket.send_json({"error": "Client not registered"})
        await websocket.close()
        return
    
    config = client_configs[client_id]
    session_id = str(uuid.uuid4())
    sessions[session_id] = []
    
    # Send greeting
    await websocket.send_json({
        "type": "greeting",
        "session_id": session_id,
        "content": config["greeting"]
    })
    
    try:
        while True:
            data = await websocket.receive_json()
            user_msg = data.get("message", "")
            
            if not user_msg:
                continue
            
            history = sessions[session_id]
            
            # Build messages
            messages = [{"role": "system", "content": config["system_prompt"]}]
            for h in history[-(config["max_turns"] * 2):]:
                messages.append(h)
            messages.append({"role": "user", "content": user_msg})
            
            # Store user message
            history.append({"role": "user", "content": user_msg})
            
            # Stream response
            start = time.time()
            full_response = ""
            
            async with httpx.AsyncClient(timeout=60.0) as client:
                async with client.stream(
                    "POST",
                    f"{OLLAMA_URL}/api/chat",
                    json={
                        "model": MODEL,
                        "messages": messages,
                        "stream": True,
                        "think": False,
                        "options": {
                            "temperature": config.get("temperature", 0.7),
                            "num_predict": 500,
                        }
                    }
                ) as response:
                    async for line in response.aiter_lines():
                        if line:
                            chunk = json.loads(line)
                            token = chunk.get("message", {}).get("content", "")
                            if token:
                                full_response += token
                                await websocket.send_json({
                                    "type": "token",
                                    "content": token
                                })
                            if chunk.get("done"):
                                break
            
            latency = int((time.time() - start) * 1000)
            
            # Store assistant response
            history.append({"role": "assistant", "content": full_response})
            
            # Send completion
            await websocket.send_json({
                "type": "done",
                "latency_ms": latency,
                "session_id": session_id
            })
    
    except WebSocketDisconnect:
        # Cleanup session after disconnect (optional: keep for analytics)
        pass


# --- Widget (embeddable) ---

@app.get("/widget/{client_id}", response_class=HTMLResponse)
async def widget(client_id: str):
    """
    Embeddable chat widget.
    Client adds one script tag to their site.
    """
    if client_id not in client_configs:
        raise HTTPException(404, "Client not found")
    
    config = client_configs[client_id]
    
    return f"""<!DOCTYPE html>
<html>
<head>
<style>
  * {{ margin: 0; padding: 0; box-sizing: border-box; }}
  body {{ font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif; }}
  #chat-container {{
    width: 100%; max-width: 400px; height: 500px;
    display: flex; flex-direction: column;
    border: 1px solid #e0e0e0; border-radius: 12px;
    overflow: hidden; background: #fff;
  }}
  #chat-header {{
    background: #1a1a2e; color: white; padding: 16px;
    font-weight: 600; font-size: 14px;
  }}
  #chat-messages {{
    flex: 1; overflow-y: auto; padding: 16px;
    display: flex; flex-direction: column; gap: 8px;
  }}
  .msg {{
    max-width: 80%; padding: 10px 14px;
    border-radius: 16px; font-size: 14px; line-height: 1.4;
    word-wrap: break-word;
  }}
  .msg.bot {{
    background: #f0f0f0; align-self: flex-start;
    border-bottom-left-radius: 4px;
  }}
  .msg.user {{
    background: #1a1a2e; color: white; align-self: flex-end;
    border-bottom-right-radius: 4px;
  }}
  .msg.streaming {{ opacity: 0.9; }}
  #chat-input-area {{
    display: flex; padding: 12px; border-top: 1px solid #e0e0e0;
    gap: 8px;
  }}
  #chat-input {{
    flex: 1; border: 1px solid #ddd; border-radius: 20px;
    padding: 10px 16px; font-size: 14px; outline: none;
  }}
  #chat-input:focus {{ border-color: #1a1a2e; }}
  #chat-send {{
    background: #1a1a2e; color: white; border: none;
    border-radius: 50%; width: 38px; height: 38px;
    cursor: pointer; font-size: 16px;
  }}
  #chat-send:hover {{ background: #16213e; }}
</style>
</head>
<body>
<div id="chat-container">
  <div id="chat-header">💬 {config['business_name']}</div>
  <div id="chat-messages"></div>
  <div id="chat-input-area">
    <input id="chat-input" placeholder="Votre message..." autocomplete="off" />
    <button id="chat-send">→</button>
  </div>
</div>
<script>
const messages = document.getElementById('chat-messages');
const input = document.getElementById('chat-input');
const btn = document.getElementById('chat-send');
const wsUrl = (location.protocol === 'https:' ? 'wss:' : 'ws:') + '//' + location.host + '/ws/{client_id}';
let ws;
let streamEl = null;

function addMsg(text, cls) {{
  const d = document.createElement('div');
  d.className = 'msg ' + cls;
  d.textContent = text;
  messages.appendChild(d);
  messages.scrollTop = messages.scrollHeight;
  return d;
}}

function connect() {{
  ws = new WebSocket(wsUrl);
  ws.onmessage = (e) => {{
    const data = JSON.parse(e.data);
    if (data.type === 'greeting') {{
      addMsg(data.content, 'bot');
    }} else if (data.type === 'token') {{
      if (!streamEl) {{
        streamEl = addMsg('', 'bot streaming');
      }}
      streamEl.textContent += data.content;
      messages.scrollTop = messages.scrollHeight;
    }} else if (data.type === 'done') {{
      if (streamEl) {{
        streamEl.classList.remove('streaming');
        streamEl = null;
      }}
      input.disabled = false;
      btn.disabled = false;
      input.focus();
    }}
  }};
  ws.onclose = () => setTimeout(connect, 2000);
}}

function send() {{
  const text = input.value.trim();
  if (!text || !ws || ws.readyState !== 1) return;
  addMsg(text, 'user');
  ws.send(JSON.stringify({{ message: text }}));
  input.value = '';
  input.disabled = true;
  btn.disabled = true;
}}

input.addEventListener('keydown', (e) => {{ if (e.key === 'Enter') send(); }});
btn.addEventListener('click', send);
connect();
</script>
</body>
</html>"""


# --- Embed script (1 line for client) ---

@app.get("/embed/{client_id}.js", response_class=HTMLResponse)
async def embed_script(client_id: str):
    """
    Embeddable script. Client adds this to their site:
    <script src="https://your-server.com/embed/{client_id}.js"></script>
    """
    base_url = os.getenv("BASE_URL", "http://localhost:8000")
    
    return f"""(function(){{
  var d=document,s=d.createElement('style'),f=d.createElement('div'),
      b=d.createElement('button');
  s.textContent='#cb-toggle{{position:fixed;bottom:20px;right:20px;width:56px;height:56px;border-radius:50%;background:#1a1a2e;color:#fff;border:none;font-size:24px;cursor:pointer;z-index:9999;box-shadow:0 4px 12px rgba(0,0,0,0.3)}}#cb-frame{{position:fixed;bottom:86px;right:20px;width:380px;height:520px;border:none;border-radius:12px;z-index:9998;box-shadow:0 8px 30px rgba(0,0,0,0.2);display:none}}';
  d.head.appendChild(s);
  f.innerHTML='<iframe id="cb-frame" src="{base_url}/widget/{client_id}"></iframe>';
  b.id='cb-toggle';b.textContent='💬';
  b.onclick=function(){{var fr=d.getElementById('cb-frame');fr.style.display=fr.style.display==='none'?'block':'none'}};
  d.body.appendChild(f.firstChild);d.body.appendChild(b);
}})();"""


# --- Health & Stats ---

@app.get("/health")
async def health():
    """Health check"""
    try:
        async with httpx.AsyncClient(timeout=5.0) as client:
            r = await client.get(f"{OLLAMA_URL}/api/tags")
            ollama_ok = r.status_code == 200
    except Exception:
        ollama_ok = False
    
    return {
        "status": "healthy" if ollama_ok else "degraded",
        "ollama": "connected" if ollama_ok else "unreachable",
        "model": MODEL,
        "active_sessions": len(sessions),
        "registered_clients": len(client_configs),
    }


@app.get("/stats")
async def stats():
    """Usage statistics"""
    total_messages = sum(len(h) for h in sessions.values())
    return {
        "active_sessions": len(sessions),
        "total_messages": total_messages,
        "registered_clients": len(client_configs),
        "clients": list(client_configs.keys()),
    }


# --- Static files for custom widget ---
if os.path.exists("static"):
    app.mount("/static", StaticFiles(directory="static"), name="static")

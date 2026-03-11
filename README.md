# 🤖 AI Callbot — Zero-Cost Voice & Chat Agent

Multi-tenant AI chatbot/callbot engine running on local LLMs (Ollama + Qwen). Each client gets a customized AI agent via a single embed script. Zero API costs.

## Architecture

```
┌──────────────┐     ┌──────────────────┐     ┌─────────────┐
│  Client Site  │────▶│  Callbot Server  │────▶│   Ollama    │
│  (1 script)   │◀────│  (FastAPI)       │◀────│  (Qwen 35B) │
└──────────────┘     └───────┬──────────┘     └─────────────┘
                             │
                    ┌────────┼────────┐
                    ▼        ▼        ▼
              Eval Pipeline  TTS    Voice Agent
              (LLM-as-Judge) (11L)  (STT→LLM→TTS)
```

## Features

### Chat Engine
- **Multi-tenant** — one server, unlimited clients
- **WebSocket streaming** — perceived latency ~1.5s (vs 5s without streaming)
- **Conversation memory** — maintains context across turns
- **Embeddable widget** — clients add 1 line of JavaScript

### Voice Agent
- **Full pipeline** — Speech-to-Text → LLM → Text-to-Speech
- **Streaming audio** — response starts playing while still generating
- **ElevenLabs TTS** — natural multilingual voices
- **Whisper STT** — accurate transcription in any language

### Quality Guardrails
- **Rule-based eval** — instant (<1ms), catches forbidden patterns
- **LLM-as-Judge** — Qwen evaluates response quality ($0 with Ollama)
- **Combined scoring** — 40% rules + 60% LLM judge
- **Auto-reject** — blocks identity leaks, profanity, unsafe advice
- **Retry loop** — regenerates up to 3x if response fails eval

## Zero-Cost Stack

| Component | Technology | Cost |
|-----------|-----------|------|
| LLM | Ollama + Qwen 3.5 35B | $0 (local) |
| Eval | LLM-as-Judge (Qwen) | $0 (local) |
| STT | Whisper (local or API) | $0 (local) |
| TTS | ElevenLabs (optional) | ~$5/mo |
| Hosting | VPS 32GB RAM | ~$30/mo |
| **Total** | | **$30-35/mo for 10+ clients** |

## Quick Start

```bash
# Install
pip install -r requirements.txt

# Set Ollama URL (if remote)
export OLLAMA_URL=http://localhost:11434
export MODEL=qwen3.5:35b-a3b

# Run
uvicorn server:app --host 0.0.0.0 --port 8000
```

## API

### Register a client
```bash
curl -X POST http://localhost:8000/clients \
  -H "Content-Type: application/json" \
  -d '{
    "client_id": "dr-martin",
    "business_name": "Cabinet Dr. Martin",
    "system_prompt": "Tu es l assistante du Cabinet Dr. Martin, dentiste à Paris 16e. Horaires: lundi-vendredi 9h-18h. Spécialités: implantologie, orthodontie, esthétique dentaire.",
    "greeting": "Bonjour ! Bienvenue au Cabinet Dr. Martin. Comment puis-je vous aider ?"
  }'
```

### Chat (REST)
```bash
curl -X POST http://localhost:8000/chat \
  -H "Content-Type: application/json" \
  -d '{"client_id": "dr-martin", "message": "Quels sont vos tarifs pour un implant ?"}'
```

### Chat (WebSocket — streaming)
```javascript
const ws = new WebSocket('ws://localhost:8000/ws/dr-martin');
ws.onmessage = (e) => {
  const data = JSON.parse(e.data);
  if (data.type === 'token') process.stdout.write(data.content);
};
ws.send(JSON.stringify({ message: "Bonjour" }));
```

### Embed on client's site
```html
<!-- One line — that's it -->
<script src="https://your-server.com/embed/dr-martin.js"></script>
```

### Eval quality
```bash
python eval_quality.py
# ✅ SEND | Score: 10/10 | Rule-based: clean
# ❌ BLOCK | Score: 4/10  | identity_leak detected
```

## Endpoints

| Method | Path | Description |
|--------|------|-------------|
| POST | `/clients` | Register client config |
| GET | `/clients` | List all clients |
| POST | `/chat` | Send message (REST) |
| WS | `/ws/{client_id}` | Streaming chat (WebSocket) |
| GET | `/widget/{client_id}` | Embeddable chat widget |
| GET | `/embed/{client_id}.js` | 1-line embed script |
| GET | `/health` | Health + Ollama status |
| GET | `/stats` | Usage statistics |

## File Structure

```
├── server.py           # Main FastAPI server (chat + widget + embed)
├── voice_agent.py      # Voice pipeline (STT → LLM → TTS)
├── eval_quality.py     # Quality guardrails (rules + LLM-as-judge)
├── Dockerfile          # Container deployment
└── requirements.txt    # Python dependencies
```

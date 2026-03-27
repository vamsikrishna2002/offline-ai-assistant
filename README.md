# Offline AI Assistant

A fully offline, local LLM benchmarking platform — run three AI models simultaneously on your own machine, measure their speed and quality, and compare them side by side. No internet required. No API keys. Everything runs on your hardware.

Built on **Ollama + FastAPI + Pydantic** with a streaming web UI and a 3-phase benchmark study.

---

## Demo Video

[![Demo Video](https://img.shields.io/badge/▶_Watch_Demo-Google_Drive-blue?style=for-the-badge)](https://drive.google.com/file/d/1Jj0Q6xwiRxDMhusBq91Hg5j5ytTJrcZd/view?usp=sharing)

---

## What It Does

| Feature | Description |
|---------|-------------|
| **Live Chat UI** | Ask any question — all 3 models answer simultaneously in real time via streaming |
| **Speed metrics** | Tokens/sec, latency, time-to-first-token shown per model after each response |
| **Temperature control** | Slider from 0.0 (precise) to 1.0 (creative) |
| **Phase 1 — Speed** | 10 questions × 3 models, measuring raw response speed by category |
| **Phase 2 — Structure** | Pydantic-validated JSON output with error-aware retry (97.6% pass rate) |
| **Phase 3 — Quality** | 30-prompt quality benchmark — scores each model on accuracy vs speed tradeoff |
| **Structured output API** | `/structured/sentiment`, `/structured/extract`, `/structured/fact` endpoints |

---

## Models

| Model | Made by | Parameters | Size | Phase 3 Score |
|-------|---------|------------|------|---------------|
| `llama3.2` | Meta | 3B | 2.0 GB | 76.7% |
| `phi4-mini` | Microsoft | 3.8B | 2.5 GB | 80.0% |
| `gemma2:2b` | Google | 2B | 1.6 GB | **96.7%** 🏆 |

---

## Benchmark Results (Phase 3 — 90 runs)

| Model | Avg Score | Avg Latency | Speed (tok/s) | Score/sec |
|-------|-----------|-------------|---------------|-----------|
| **gemma2:2b** | **96.7%** | 5.98s | **31.4** | **0.1615** |
| phi4-mini | 80.0% | 8.21s | 19.6 | 0.0975 |
| llama3.2 | 76.7% | 6.37s | 25.7 | 0.1204 |

Score by category:

| Category | gemma2:2b | llama3.2 | phi4-mini |
|----------|-----------|----------|-----------|
| code | 100% | 100% | 100% |
| factual | 100% | 100% | 100% |
| summarization | 100% | 100% | 90% |
| edge cases | 90% | 70% | 80% |
| json structured | 90% | 70% | 70% |
| **reasoning** | **100%** | **20%** | **40%** |

> **Key finding:** Reasoning is the biggest differentiator. gemma2:2b solved all 5 multi-step logic problems. llama3.2 solved only 1.

---

## Prerequisites

You need three things installed before cloning this project:

### 1. Python 3.9 or higher

```bash
python3 --version
# Should show Python 3.9.x or higher
```

Download from [python.org](https://www.python.org/downloads/) if not installed.

### 2. Ollama

Ollama runs the AI models locally on your machine.

**macOS / Linux:**
```bash
curl -fsSL https://ollama.com/install.sh | sh
```

**Windows:** Download the installer from [ollama.com](https://ollama.com)

After installing, verify it works:
```bash
ollama --version
```

### 3. Download the AI models

Pull all three models (this downloads ~6 GB total — do this on WiFi):

```bash
ollama pull llama3.2
ollama pull phi4-mini
ollama pull gemma2:2b
```

This only needs to be done once. Models are stored locally and work offline forever after.

---

## Setup

### Step 1 — Clone the repo

```bash
git clone https://github.com/vamsikrishna-1763/offline-ai-assistant.git
cd offline-ai-assistant
```

### Step 2 — Create a virtual environment

```bash
python3 -m venv venv
```

Activate it:

```bash
# macOS / Linux
source venv/bin/activate

# Windows
venv\Scripts\activate
```

You should see `(venv)` in your terminal prompt.

### Step 3 — Install dependencies

```bash
pip install -r requirements.txt
```

### Step 4 — Set up environment config

```bash
cp .env.example .env
```

The default `.env` points to `http://localhost:11434` which is where Ollama runs. No changes needed unless you're running Ollama on a different machine.

### Step 5 — Start Ollama

Make sure Ollama is running in the background:

```bash
ollama serve
```

> On macOS, Ollama may already be running as a menu bar app. You can skip this step if it's already running.

### Step 6 — Start the server

```bash
uvicorn api.main:app --port 8000
```

You should see:
```
INFO:     Uvicorn running on http://127.0.0.1:8000
```

### Step 7 — Open the app

Open your browser and go to:

```
http://localhost:8000
```

You'll see the web interface with all three models ready to use.

---

## Usage

### Live Chat

1. Type your question in the text box
2. Adjust the **temperature** slider (0.0 = precise, 0.7 = balanced, 1.0 = creative)
3. Press **Enter** or click **Send**
4. All three models respond simultaneously in real time

After all three respond, a **round summary** appears showing which model was fastest, had lowest latency, and quickest start time.

### Tabs

| Tab | What it shows |
|-----|---------------|
| **💬 Live Chat** | Interactive chat with all 3 models side by side |
| **⚡ Phase 1** | Speed benchmark results — 10 questions × 3 models |
| **🔧 Phase 2** | Structured output reliability study — 42 runs, live demo |
| **🏆 Phase 3** | Quality vs speed tradeoff — 90 runs, scoring charts |
| **⚙️ System** | Hardware, model info, all API endpoints |

### Phase 2 Live Demo (in the UI)

On the **Phase 2** tab, there's a live demo section where you can:
- Choose a task type: Sentiment / Entity Extraction / Fact
- Choose a model
- Choose temperature
- Enter your own text and get back structured JSON validated by Pydantic

---

## Running the Benchmarks Yourself

### Phase 1 — Speed benchmark

```bash
python -m benchmark.run_benchmark
```

Results saved to `results/benchmark_YYYYMMDD.csv`. Then analyze:

```bash
python -m benchmark.analyze
# Filter by model:
python -m benchmark.analyze --model llama3.2
# Filter by category:
python -m benchmark.analyze --category factual
```

### Phase 2 — Structured output reliability

```bash
python -m benchmark.phase2_benchmark
```

Runs 42 tests (7 prompts × 3 models × 2 temperatures) with Pydantic validation and error-aware retry.

### Phase 3 — Quality vs speed tradeoff

```bash
python -m benchmark.phase3_benchmark
```

Runs all 30 prompts × 3 models (90 total). Results saved to `results/phase3_TIMESTAMP.csv`.

After the run, fill in the `manual_score` column in the CSV for prompts that need human review (reasoning, summarization, json_structured), then generate the report:

```bash
python -m benchmark.phase3_report
```

---

## API Endpoints

All endpoints run on `http://localhost:8000`.

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/` | Web UI |
| GET | `/health` | Health check |
| GET | `/models` | List models loaded from Ollama |
| POST | `/chat` | Blocking chat — returns full response + metrics |
| POST | `/stream` | Streaming chat via Server-Sent Events |
| POST | `/structured/sentiment` | Classify text sentiment → `{sentiment, confidence, reasoning}` |
| POST | `/structured/extract` | Extract person info → `{name, age, job, city}` |
| POST | `/structured/fact` | Answer factual question → `{answer, confidence, reasoning}` |

### Example — `/chat`

```bash
curl -X POST http://localhost:8000/chat \
  -H "Content-Type: application/json" \
  -d '{"prompt": "What is the capital of France?", "model": "llama3.2", "temperature": 0.7}'
```

Response:
```json
{
  "model": "llama3.2",
  "prompt": "What is the capital of France?",
  "response": "The capital of France is Paris.",
  "metrics": {
    "total_latency_s": 1.23,
    "tokens_per_second": 26.4,
    "time_to_first_token_ms": 380.1,
    "tokens_generated": 9
  }
}
```

### Example — `/structured/sentiment`

```bash
curl -X POST http://localhost:8000/structured/sentiment \
  -H "Content-Type: application/json" \
  -d '{"prompt": "I love this product!", "model": "gemma2:2b", "temperature": 0.0}'
```

Response:
```json
{
  "text": "I love this product!",
  "sentiment": "positive",
  "confidence": "high",
  "reasoning": "Strong positive language: 'love'."
}
```

---

## Project Structure

```
offline-ai-assistant/
├── api/
│   ├── main.py               # FastAPI server — all endpoints
│   ├── ollama_client.py      # Ollama wrapper with metrics collection
│   └── structured/
│       ├── schemas.py        # Pydantic schemas (Sentiment, Extract, Fact)
│       ├── extractor.py      # JSON extractor (4 strategies) + error-aware retry
│       └── temperature_test.py
├── benchmark/
│   ├── run_benchmark.py      # Phase 1: speed benchmark
│   ├── analyze.py            # Phase 1: CSV analysis with --model/--category flags
│   ├── phase2_benchmark.py   # Phase 2: structured output reliability test
│   ├── phase3_prompts.json   # Phase 3: 30 standardized prompts
│   ├── phase3_benchmark.py   # Phase 3: quality benchmark runner
│   └── phase3_report.py      # Phase 3: report generator
├── frontend/
│   └── index.html            # Full web UI (all 5 tabs)
├── results/                  # Benchmark CSVs and reports (included)
├── .env.example              # Copy to .env — set OLLAMA_HOST
├── requirements.txt
└── README.md
```

---

## Tech Stack

| Component | Version |
|-----------|---------|
| Python | 3.9+ |
| FastAPI | 0.115.0 |
| Uvicorn | 0.30.6 |
| Ollama Python SDK | 0.3.3 |
| Pydantic | 2.8.2 |
| python-dotenv | 1.0.1 |
| requests | 2.32.3 |

---

## Hardware Used

- **Machine:** Apple MacBook (M1 chip)
- **RAM:** 8 GB unified memory
- **GPU:** M1 integrated (Metal acceleration via Ollama)
- **Internet:** Not required after model download

This project is designed to run on any laptop. Performance will vary based on your hardware — faster CPU/GPU = higher tok/s.

---

## Troubleshooting

**Ollama not found / connection refused**
```bash
# Start Ollama manually
ollama serve
```

**Model not found error**
```bash
# Pull the missing model
ollama pull llama3.2
ollama pull phi4-mini
ollama pull gemma2:2b
```

**Port 8000 already in use**
```bash
# Use a different port
uvicorn api.main:app --port 8001
# Then open http://localhost:8001
```

**`ModuleNotFoundError`**
```bash
# Make sure venv is activated
source venv/bin/activate
pip install -r requirements.txt
```

---

## License

MIT — free to use, modify, and distribute.

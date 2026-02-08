# RAG Application (Retrieval-Augmented Generation)

A fully local RAG system that lets you ask questions over your own documents. Uses HuggingFace models for both embeddings and text generation — **no API keys or cloud costs required**.

## Project Structure

```
rag-project/
├── data/
│   ├── documents/          # Drop your .txt, .pdf, .md files here
│   └── vectorstore/        # FAISS index (auto-generated)
├── src/rag/
│   ├── config.py           # Configuration (env vars + defaults)
│   ├── document_loader.py  # Load .txt, .pdf, .md files
│   ├── chunker.py          # Split documents into chunks
│   ├── embeddings.py       # HuggingFace sentence-transformers
│   ├── vector_store.py     # FAISS vector store
│   ├── chain.py            # RAG chain (retrieval + generation)
│   └── main.py             # CLI entry point
├── tests/
├── requirements.txt
├── .env.example
└── README.md
```

## Quick Start

### 1. Prerequisites

- Python 3.10+
- pip

### 2. Install Dependencies

```bash
cd rag-project
pip install -r requirements.txt
```

### 3. Configure (Optional)

Copy the example env file and adjust settings if needed:

```bash
cp .env.example .env
```

Default values work out of the box — no API key needed.

| Variable | Default | Description |
|----------|---------|-------------|
| `LLM_MODEL` | `google/flan-t5-base` | HuggingFace model for generation |
| `EMBEDDING_MODEL` | `all-MiniLM-L6-v2` | Sentence-transformer for embeddings |
| `CHUNK_SIZE` | `1000` | Characters per chunk |
| `CHUNK_OVERLAP` | `200` | Overlap between chunks |
| `TOP_K` | `4` | Number of documents to retrieve |
| `MAX_NEW_TOKENS` | `512` | Max tokens in generated answer |

### 4. Add Your Documents

Place your files in the `data/documents/` directory:

```bash
cp /path/to/your/files/*.pdf data/documents/
cp /path/to/your/files/*.txt data/documents/
```

Supported formats: `.txt`, `.pdf`, `.md`

### 5. Ingest Documents

```bash
cd src
python -m rag.main ingest
```

This loads documents, splits them into chunks, generates embeddings, and saves the FAISS index to `data/vectorstore/`.

### 6. Query

**Single question:**
```bash
python -m rag.main query "What is machine learning?"
```

**With source references:**
```bash
python -m rag.main query "What is machine learning?" --sources
```

**Interactive chat session:**
```bash
python -m rag.main chat
```

## Swap Models

You can use larger models for better quality by editing `.env`:

| Model | Size | Quality | Speed |
|-------|------|---------|-------|
| `google/flan-t5-small` | ~300MB | Basic | Fastest |
| `google/flan-t5-base` | ~990MB | Good (default) | Fast |
| `google/flan-t5-large` | ~3GB | Better | Moderate |
| `google/flan-t5-xl` | ~12GB | Best | Slow (needs GPU) |

```env
LLM_MODEL=google/flan-t5-large
```

---

## Deployment Guide (Low-Cost Options)

### Option 1: Run on Your Own Machine — $0

Best for personal use or small teams.

```bash
# Just run directly
cd src
python -m rag.main chat
```

**Cost:** Free
**Pros:** Zero cost, full privacy, no internet needed after model download
**Cons:** Tied to your machine, not accessible remotely

---

### Option 2: Deploy on a Free-Tier Cloud VM

**Providers with free tiers:**

| Provider | Free Offer | RAM | Notes |
|----------|-----------|-----|-------|
| Oracle Cloud | Always Free | 24GB ARM | Best free tier for ML |
| Google Cloud | $300 credit (90 days) | Varies | Good for testing |
| AWS | 12 months free t2.micro | 1GB | Too small for LLM, fine for embedding-only |

**Steps for Oracle Cloud (recommended free option):**

```bash
# 1. Create a free ARM instance (4 OCPU, 24GB RAM)
# 2. SSH into the instance
ssh ubuntu@<your-ip>

# 3. Clone and set up
git clone <your-repo-url> && cd rag-project
pip install -r requirements.txt

# 4. Ingest and run
cd src
python -m rag.main ingest
python -m rag.main chat
```

**Cost:** $0/month

---

### Option 3: Deploy as an API with FastAPI — $5-10/month

Add a simple API wrapper to serve the RAG system over HTTP.

**1. Install FastAPI:**
```bash
pip install fastapi uvicorn
```

**2. Create `src/rag/api.py`:**
```python
from fastapi import FastAPI
from rag.embeddings import EmbeddingManager
from rag.vector_store import VectorStore
from rag.chain import RAGChain

app = FastAPI()

# Load once at startup
emb = EmbeddingManager()
store = VectorStore(emb.get_embeddings())
store.load()
chain = RAGChain(store)

@app.get("/query")
def query(q: str):
    result = chain.ask_with_sources(q)
    return result

@app.get("/health")
def health():
    return {"status": "ok"}
```

**3. Run:**
```bash
cd src
uvicorn rag.api:app --host 0.0.0.0 --port 8000
```

**4. Query:**
```bash
curl "http://localhost:8000/query?q=What+is+AI"
```

**Deploy on cheap VPS providers:**

| Provider | Plan | RAM | Cost |
|----------|------|-----|------|
| Hetzner | CX22 | 4GB | $4/month |
| DigitalOcean | Basic | 2GB | $6/month |
| Vultr | Cloud Compute | 2GB | $6/month |
| Linode | Nanode | 2GB | $5/month |

---

### Option 4: Deploy with Docker — $5-10/month

**1. Create `Dockerfile`:**
```dockerfile
FROM python:3.13-slim

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .

# Pre-download models at build time
RUN python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('all-MiniLM-L6-v2')"
RUN python -c "from transformers import AutoModelForSeq2SeqLM, AutoTokenizer; AutoTokenizer.from_pretrained('google/flan-t5-base'); AutoModelForSeq2SeqLM.from_pretrained('google/flan-t5-base')"

EXPOSE 8000
CMD ["uvicorn", "rag.api:app", "--host", "0.0.0.0", "--port", "8000"]
```

**2. Build and run:**
```bash
docker build -t rag-app .
docker run -p 8000:8000 -v ./data:/app/data rag-app
```

**Deploy to cheap container platforms:**

| Platform | Free Tier | Paid | Notes |
|----------|-----------|------|-------|
| Railway | 500 hrs/month | $5/month | Easy deploy from Git |
| Render | Free (sleeps) | $7/month | Auto-deploy from Git |
| Fly.io | 3 shared VMs | $5/month | Edge deployment |

---

### Option 5: Serverless (Lowest Idle Cost) — $0-3/month

Best when traffic is low/sporadic. You only pay for actual usage.

| Platform | Free Requests | Cost After Free Tier |
|----------|--------------|---------------------|
| Google Cloud Run | 2M requests/month | $0.00002/request |
| AWS Lambda + ECR | 1M requests/month | $0.0000002/request |

> **Note:** Cold starts can be 30-60s for model loading. Best suited for non-real-time use cases.

---

## Cost Comparison Summary

| Method | Monthly Cost | Best For |
|--------|-------------|----------|
| Local machine | $0 | Personal use |
| Oracle Cloud free tier | $0 | Small team, always-on |
| Cheap VPS + FastAPI | $4-6 | Production API |
| Docker on Railway/Render | $5-7 | Easy CI/CD deployment |
| Serverless (Cloud Run) | $0-3 | Low-traffic apps |

## Tips to Keep Costs Down

1. **Use small models** — `flan-t5-base` (1GB) runs fine on 2GB RAM VMs
2. **Pre-build your FAISS index** locally, then deploy only the index + query code
3. **Cache model files** in Docker layers to avoid re-downloading on every deploy
4. **Use ARM instances** where available (Oracle, AWS Graviton) — cheaper and efficient
5. **Scale to zero** with serverless if traffic is unpredictable

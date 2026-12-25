# FinBase RAG Customer Support Assistant
Answers financial questions from six FinBase policy PDFs, shows its sources, and says when the answer is not in the documents.

## Features
- Grounded answers with PDF name, page and section citations
- Hybrid search: semantic (FAISS) + keyword (BM25)
- Short follow-up questions ("And after 24 months?")
- Says "not found" for unsupported questions

## Architecture
```mermaid
flowchart LR
  P[6 PDFs] --> C[Extract and clean] --> K[Section/FAQ chunks] --> E[MiniLM embeddings] --> F[(FAISS)]
  K --> B[(BM25)]
  Q[Question] --> R[Rank fusion, remove repeats, top 8]
  F --> R
  B --> R
  R --> L[Gemini] --> A[Answer + citations]
```

## Models and choices
| Part | Choice | Why |
|---|---|---|
| PDF extraction | pdfplumber | Keeps table rows readable |
| Chunking | By section and FAQ, about 900 characters, 1 line overlap | Keeps headings with their content |
| Embeddings | all-MiniLM-L6-v2 (FastEmbed) | Small, runs locally |
| Vector store | FAISS flat index, in memory | Exact search, rebuilt at startup |
| LLM | gemini-3.5-flash-lite, temperature 0 | Low cost, fast |

Hallucination control: minimum similarity check, context-only prompt, and citations taken from chunk metadata.

## Setup (Windows)
    python -m venv venv
    venv\Scripts\python -m pip install -r requirements.txt
    copy .env.example .env
    venv\Scripts\python -m uvicorn app:app

Open http://127.0.0.1:8000. On macOS/Linux use `venv/bin/python` and `cp`.

## Environment variables
| Name | Meaning |
|---|---|
| GEMINI_API_KEY | Your Google AI Studio key |
| GEMINI_MODEL | gemini-3.5-flash-lite |
| MIN_SIMILARITY | Retrieval cut-off, 0.2 |

## API
`POST /api/chat` with `{"question": "...", "previous": ""}` returns `{"answer": "...", "sources": [{"id", "source", "page", "section"}]}`. Interactive docs: `/docs`.

## Evaluation
Run `python evaluate.py`. The set in `questions.json` has 26 questions (23 answerable, 3 unanswerable).

| Run (24 questions) | Result |
|---|---|
| First full run, answer check | 21/24 |
| After fixes, answer check | 24/24 |
| Hit@8 / MRR (correct PDF) | 1.00 / 1.00 |

Manual testing then found two failures (a paraphrased UPI refund question and a two-part UPI limit question). Both were fixed, added to the set and checked in the browser. The full 26-question run has not been recorded after that change.

Caveats: answers are checked by key strings, retrieval is measured per document, and fixes were tuned on these questions, so scores are optimistic.

## Deployment
Live URL: https://finbase-rag-assistant-3p3b.onrender.com/ (free instance: the first request after idle can take a minute or more).
Build: `pip install -r requirements.txt`. Start: `uvicorn app:app --host 0.0.0.0 --port $PORT`. Set the environment variables on the host.

## Limitations and future work
- Follow-ups use only the previous question.
- Tables are read as text lines; some PDF typos are kept as they are.
- Next: reranking, section-level retrieval metrics, streaming.

"""
Стадии 4-5 RAG-пайплайна: гибридный поиск -> генерация ответа.

POST /ask {"question": "..."}  ->  {"answer": "...", "sources": [...]}

Стадия 4 (поиск):
- векторный поиск в Qdrant (top_k по косинусному сходству) — ловит смысловую
  близость, даже если слова в вопросе и документе разные;
- полнотекстовый поиск в Postgres (ts_rank по tsvector) — ловит точные
  термины/аббревиатуры, которые embedding может "смазать";
- гибридный скор = взвешенная сумма нормализованных оценок обоих поисков
  (простой, но рабочий вариант RRF/weighted-fusion).

Стадия 5 (генерация):
- если задан OPENAI_API_KEY — собираем контекст из top-N чанков и просим
  LLM ответить строго на основе контекста;
- если ключа нет (офлайн-демо/экономия) — делаем честный fallback:
  возвращаем сами найденные чанки как "экстрактивный ответ" с пометкой,
  что этап генерации LLM отключён.
"""

import os

from fastapi import FastAPI
from pydantic import BaseModel
from sentence_transformers import SentenceTransformer
from qdrant_client import QdrantClient
import psycopg2
import psycopg2.extras

EMBED_MODEL = "paraphrase-multilingual-MiniLM-L12-v2"
COLLECTION = "docs"
TOP_K = 5

app = FastAPI(title="RAG по регламентам компании")
model = SentenceTransformer(EMBED_MODEL)

qdrant = QdrantClient(
    host=os.environ.get("QDRANT_HOST", "localhost"),
    port=int(os.environ.get("QDRANT_PORT", 6333)),
)

PG_DSN = (
    f"host={os.environ.get('POSTGRES_HOST', 'localhost')} "
    f"port={os.environ.get('POSTGRES_PORT', 5432)} "
    f"dbname={os.environ.get('POSTGRES_DB', 'ragdb')} "
    f"user={os.environ.get('POSTGRES_USER', 'rag')} "
    f"password={os.environ.get('POSTGRES_PASSWORD', 'ragpass')}"
)

OPENAI_API_KEY = os.environ.get("OPENAI_API_KEY", "").strip()


class AskRequest(BaseModel):
    question: str


def vector_search(question: str, top_k: int = TOP_K):
    vector = model.encode(question).tolist()
    hits = qdrant.query_points(
        collection_name=COLLECTION, query=vector, limit=top_k, with_payload=True
    ).points
    return [
        {
            # Qdrant отдаёт id с дефисами (UUID), в Postgres он без дефисов — приводим к одному виду
            "chunk_id": str(h.id).replace("-", ""),
            "doc_name": h.payload["doc_name"],
            "chunk_text": h.payload["chunk_text"],
            "vector_score": h.score,
        }
        for h in hits
    ]


def fulltext_search(question: str, top_k: int = TOP_K):
    conn = psycopg2.connect(PG_DSN)
    cur = conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor)
    cur.execute(
        """
        SELECT chunk_id, doc_name, chunk_text,
               ts_rank(tsv, plainto_tsquery('russian', %s)) AS text_score
        FROM chunks
        WHERE tsv @@ plainto_tsquery('russian', %s)
        ORDER BY text_score DESC
        LIMIT %s
        """,
        (question, question, top_k),
    )
    rows = cur.fetchall()
    cur.close()
    conn.close()
    return rows


def hybrid_search(question: str, top_k: int = TOP_K, w_vector: float = 0.6, w_text: float = 0.4):
    """Простое взвешенное слияние (weighted fusion) векторного и полнотекстового скора."""
    v_hits = vector_search(question, top_k)
    t_hits = fulltext_search(question, top_k)

    def normalize(hits, key):
        values = [h[key] for h in hits] or [0]
        max_v = max(values) or 1
        return {h["chunk_id"]: h[key] / max_v for h in hits}

    v_norm = normalize(v_hits, "vector_score")
    t_norm = normalize(t_hits, "text_score")

    by_id = {h["chunk_id"]: h for h in v_hits}
    for h in t_hits:
        by_id.setdefault(h["chunk_id"], h)

    scored = []
    for cid, h in by_id.items():
        score = w_vector * v_norm.get(cid, 0) + w_text * t_norm.get(cid, 0)
        scored.append({**h, "hybrid_score": score})

    scored.sort(key=lambda x: x["hybrid_score"], reverse=True)
    return scored[:top_k]


def generate_answer(question: str, chunks: list[dict]) -> str:
    context = "\n\n".join(f"[{c['doc_name']}] {c['chunk_text']}" for c in chunks)

    if not OPENAI_API_KEY:
        top = chunks[0]["chunk_text"] if chunks else "ничего не найдено"
        return (
            "[LLM-генерация отключена: нет OPENAI_API_KEY, показан экстрактивный "
            f"ответ по найденному контексту] {top}"
        )

    from openai import OpenAI

    client = OpenAI(api_key=OPENAI_API_KEY)
    resp = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {
                "role": "system",
                "content": (
                    "Ты помощник, отвечающий на вопросы сотрудников только на основе "
                    "предоставленного контекста. Если в контексте нет ответа — честно "
                    "скажи, что не нашёл информацию."
                ),
            },
            {"role": "user", "content": f"Контекст:\n{context}\n\nВопрос: {question}"},
        ],
    )
    return resp.choices[0].message.content


@app.post("/ask")
def ask(req: AskRequest):
    chunks = hybrid_search(req.question)
    answer = generate_answer(req.question, chunks)
    return {
        "answer": answer,
        "sources": [
            {"doc_name": c["doc_name"], "chunk_text": c["chunk_text"]} for c in chunks
        ],
    }


@app.get("/health")
def health():
    return {"status": "ok"}

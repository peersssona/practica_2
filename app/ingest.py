"""
Стадии 1-3 RAG-пайплайна: ingestion -> chunking -> embedding.

1. Ingestion: читаем все документы из /app/documents (.txt, .pdf, .docx).
   В демо-наборе лежат .txt как стенд-ин для регламентов компании — в проде
   это были бы PDF/DOCX из корпоративного хранилища (SharePoint/S3/MinIO),
   но код для pdf/docx уже написан и реально отрабатывает, если такие файлы
   положить в documents/.
2. Chunking: режем текст на чанки фиксированного размера с перекрытием
   (overlap), чтобы не разрывать мысль ровно на границе чанка.
3. Embedding: считаем векторное представление каждого чанка моделью
   sentence-transformers (multilingual, подходит для русского текста).

Результат пишется в обе системы хранения:
- Qdrant   — вектор + payload (для векторного поиска, стадия 4)
- Postgres — исходный текст чанка (для полнотекстового поиска, стадия 4)
"""

import hashlib
import os
import time

from pypdf import PdfReader
from docx import Document as DocxDocument
from sentence_transformers import SentenceTransformer
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct
import psycopg2

DOCS_DIR = "/app/documents"
CHUNK_SIZE = 500       # символов
CHUNK_OVERLAP = 100    # символов
COLLECTION = "docs"
EMBED_MODEL = "paraphrase-multilingual-MiniLM-L12-v2"


def read_txt(path: str) -> str:
    with open(path, "r", encoding="utf-8") as f:
        return f.read()


def read_pdf(path: str) -> str:
    reader = PdfReader(path)
    return "\n".join(page.extract_text() or "" for page in reader.pages)


def read_docx(path: str) -> str:
    doc = DocxDocument(path)
    return "\n".join(p.text for p in doc.paragraphs)


def load_documents() -> list[tuple[str, str]]:
    """Возвращает список (имя_файла, текст)."""
    out = []
    for name in sorted(os.listdir(DOCS_DIR)):
        path = os.path.join(DOCS_DIR, name)
        if name.endswith(".txt"):
            out.append((name, read_txt(path)))
        elif name.endswith(".pdf"):
            out.append((name, read_pdf(path)))
        elif name.endswith(".docx"):
            out.append((name, read_docx(path)))
    return out


def chunk_text(text: str, size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[str]:
    text = " ".join(text.split())  # нормализуем пробелы/переносы
    chunks = []
    start = 0
    while start < len(text):
        end = start + size
        chunks.append(text[start:end])
        start = end - overlap
    return [c for c in chunks if c.strip()]


def wait_for_services(qdrant_host, qdrant_port, pg_dsn, retries=20):
    for _ in range(retries):
        try:
            QdrantClient(host=qdrant_host, port=qdrant_port).get_collections()
            psycopg2.connect(pg_dsn).close()
            return
        except Exception:
            time.sleep(2)
    raise RuntimeError("Qdrant/Postgres не поднялись вовремя")


def main():
    qdrant_host = os.environ.get("QDRANT_HOST", "localhost")
    qdrant_port = int(os.environ.get("QDRANT_PORT", 6333))
    pg_dsn = (
        f"host={os.environ.get('POSTGRES_HOST', 'localhost')} "
        f"port={os.environ.get('POSTGRES_PORT', 5432)} "
        f"dbname={os.environ.get('POSTGRES_DB', 'ragdb')} "
        f"user={os.environ.get('POSTGRES_USER', 'rag')} "
        f"password={os.environ.get('POSTGRES_PASSWORD', 'ragpass')}"
    )

    print("[ingest] жду Qdrant и Postgres...")
    wait_for_services(qdrant_host, qdrant_port, pg_dsn)

    print("[ingest] читаю документы из", DOCS_DIR)
    documents = load_documents()
    print(f"[ingest] найдено документов: {len(documents)}")

    print("[ingest] загружаю embedding-модель:", EMBED_MODEL)
    model = SentenceTransformer(EMBED_MODEL)
    get_dim = getattr(model, "get_embedding_dimension", None) or model.get_sentence_embedding_dimension
    vector_size = get_dim()

    qdrant = QdrantClient(host=qdrant_host, port=qdrant_port)
    collections = [c.name for c in qdrant.get_collections().collections]
    if COLLECTION in collections:
        print(f"[ingest] коллекция {COLLECTION} уже существует — пересоздаю")
        qdrant.delete_collection(COLLECTION)
    qdrant.create_collection(
        collection_name=COLLECTION,
        vectors_config=VectorParams(size=vector_size, distance=Distance.COSINE),
    )

    conn = psycopg2.connect(pg_dsn)
    cur = conn.cursor()
    cur.execute("TRUNCATE TABLE chunks")

    points = []
    total_chunks = 0
    for doc_name, text in documents:
        chunks = chunk_text(text)
        for i, chunk in enumerate(chunks):
            chunk_id = hashlib.md5(f"{doc_name}:{i}".encode()).hexdigest()
            vector = model.encode(chunk).tolist()
            points.append(
                PointStruct(
                    id=chunk_id,
                    vector=vector,
                    payload={"doc_name": doc_name, "chunk_index": i, "chunk_text": chunk},
                )
            )
            cur.execute(
                "INSERT INTO chunks (chunk_id, doc_name, chunk_text) VALUES (%s, %s, %s) "
                "ON CONFLICT (chunk_id) DO NOTHING",
                (chunk_id, doc_name, chunk),
            )
            total_chunks += 1

    if points:
        qdrant.upsert(collection_name=COLLECTION, points=points)
    conn.commit()
    cur.close()
    conn.close()

    print(f"[ingest] готово: {len(documents)} документов -> {total_chunks} чанков "
          f"-> Qdrant('{COLLECTION}') + Postgres('chunks')")


if __name__ == "__main__":
    main()

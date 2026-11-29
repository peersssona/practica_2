-- Таблица чанков документов для полнотекстового поиска (часть гибридного поиска).
-- Вектора тех же чанков хранятся отдельно в Qdrant (payload содержит chunk_id,
-- чтобы результаты из Postgres и Qdrant можно было сопоставить друг с другом).

CREATE TABLE IF NOT EXISTS chunks (
    chunk_id    TEXT PRIMARY KEY,
    doc_name    TEXT NOT NULL,
    chunk_text  TEXT NOT NULL,
    tsv         tsvector GENERATED ALWAYS AS (to_tsvector('russian', chunk_text)) STORED
);

CREATE INDEX IF NOT EXISTS idx_chunks_tsv ON chunks USING GIN (tsv);

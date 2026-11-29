# RAG по регламентам компании — Практическая №2, вариант 3

Сервис отвечает на вопросы сотрудников по содержимому внутренних регламентов.
Реализован RAG-пайплайн от документа до ответа: ingestion → chunking → embedding →
гибридный поиск (вектор + полнотекст) → генерация.

![Архитектура](architecture.png)

## Как запустить

Нужен Docker Desktop.

```bash
docker compose up -d --build
```

Первая сборка занимает 5–10 минут (ставятся библиотеки), при первом старте
контейнер `rag-app` скачивает embedding-модель (~450 МБ) и индексирует документы
из `app/documents/`. Прогресс: `docker compose logs -f rag-app`. API готово, когда
в логах появилась строка `Uvicorn running on http://0.0.0.0:8000`.

```bash
docker ps
curl http://localhost:8000/health
```

Задать вопрос (удобнее всего через Swagger в браузере: http://localhost:8000/docs
-> POST /ask -> Try it out):

```json
{"question": "За сколько дней подавать заявление на отпуск?"}
```

Qdrant Dashboard: http://localhost:6333/dashboard

Генерация через LLM включается, если передать ключ OpenAI:

```bash
OPENAI_API_KEY=sk-... docker compose up -d --build
```

Без ключа `/ask` работает в режиме экстрактивного fallback: возвращает найденные
фрагменты регламентов, о чём честно сообщает поле `answer`.

## Структура

```
docker-compose.yml        qdrant + postgres + rag-app
db/init.sql               таблица chunks + tsvector/GIN для полнотекстового поиска
app/Dockerfile            образ rag-app (CPU-версия PyTorch)
app/ingest.py             ingestion -> chunking -> embedding (стадии 1-3)
app/main.py               hybrid search -> generation, FastAPI /ask (стадии 4-5)
app/documents/            демо-регламенты (.txt вместо PDF/DOCX)
architecture.drawio       схема (исходник draw.io)
architecture.png          схема (картинка)
отчет.md                  отчёт по форме
```

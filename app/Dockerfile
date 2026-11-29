FROM python:3.11-slim

WORKDIR /app

# Повторы и увеличенный таймаут на случай нестабильной сети.
ENV PIP_DEFAULT_TIMEOUT=120 \
    PIP_RETRIES=10 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

# CPU-версия PyTorch (~200 МБ). Обычная версия тянет ~3 ГБ CUDA-библиотек,
# которые в контейнере без GPU не нужны.
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

# При старте контейнера: сначала индексируем документы (ingest), потом поднимаем API.
CMD ["sh", "-c", "python ingest.py && uvicorn main:app --host 0.0.0.0 --port 8000"]

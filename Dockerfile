FROM python:3.14-slim

WORKDIR /app

COPY requirements-runtime.txt .

RUN pip install --no-cache-dir -r requirements-runtime.txt

COPY app ./app
COPY data/runbooks/*.md ./data/runbooks/
COPY data/logs.json ./data/logs.json

EXPOSE 8000

CMD ["python", "-m", "uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]

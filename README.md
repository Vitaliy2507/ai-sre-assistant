# AI SRE Assistant

Локальный помощник для расследования инцидентов. FastAPI принимает ручные запросы. Оркестратор получает контекст из ранбуков, обращается к Ollama и выполняет разрешённые MCP-инструменты чтения журналов. Вебхуки Grafana и Alertmanager входят в целевую архитектуру.

## Структура репозитория

| Путь | Назначение |
|---|---|
| `app/main.py`, `app/config.py` | HTTP API и централизованные настройки |
| `app/agent/`, `app/llm/` | Оркестратор, промпты, контракт LLM и адаптер Ollama |
| `app/mcp_client/`, `app/mcp_server.py` | MCP-сессия, исполнитель и диагностические инструменты |
| `app/rag/`, `data/` | Поиск по ранбукам, локальные журналы и ранбуки |
| `tests/unit/`, `tests/integration/` | Изолированные проверки и проверки взаимодействия компонентов |
| `scripts/` | Ручные диагностические команды |
| `Dockerfile`, `helm/`, `k8s/` | Определения сборки и развёртывания |

## Локальный запуск

Выполняйте команды из корня репозитория. Для локального окружения используйте Python 3.14.

```sh
python3.14 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Для расследований запустите Ollama и подготовьте чат-модель и модель эмбеддингов, заданные в настройках. По умолчанию обе используются через `http://localhost:11434`. FastAPI поднимает локальный MCP-сеанс для каждого расследования. Интерактивная документация доступна по адресу `http://127.0.0.1:8000/docs`.

### Настройки

При необходимости скопируйте `.env.example` в `.env` в корне проекта. Переменные окружения имеют приоритет над `.env`. Адреса указываются без `/api/chat` и `/api/embed`.

| Переменная | Значение по умолчанию |
|---|---|
| `LLM_BASE_URL` | `http://localhost:11434` |
| `LLM_MODEL` | `qwen3:8b` |
| `LLM_REQUEST_TIMEOUT` | 120 секунд |
| `EMBEDDING_BASE_URL` | `http://localhost:11434` |
| `EMBEDDING_MODEL` | `nomic-embed-text` |
| `EMBEDDING_REQUEST_TIMEOUT` | 30 секунд |
| `MAX_AGENT_ITERATIONS` | 5 |
| `RAG_TOP_K` | 3 |
| `RAG_MIN_SIMILARITY_SCORE` | 0.65 |

## HTTP API

- `GET /health` возвращает `200` и `{"status":"ok"}`. Проверка показывает доступность API.
- `POST /incident` принимает `service`, `severity` и `description` как строки, а `duration` как неотрицательное целое. Ответ `200` содержит `service`, `severity` и `analysis` со значением `URGENT`, `INVESTIGATE`, `NORMAL` или `UNKNOWN`.
- `POST /incident/analyze` принимает те же обязательные поля и необязательный `correlation_id` как строку или `null`. Расследование выполняется в рамках запроса. Ответ содержит `service`, `severity`, `status`, `iterations` и `report`.

### Пример запроса к `/incident/analyze`

```json
{
  "service": "payment-service",
  "severity": "warning",
  "description": "Transaction processing is slow and confirmations are pending",
  "duration": 3,
  "correlation_id": "tx-123456"
}
```

| HTTP | `status` | `report` |
|---|---|---|
| 200 | `completed` | Итоговый текст расследования |
| 200 | `partial` | Частичный отчёт с пометкой об исчерпании бюджета вызовов |
| 502 | `failed` | `null` |
| 504 | `iteration_limit` | `null` |
| 500 | `failed` | `null` |

Ошибки валидации запроса возвращают стандартный ответ FastAPI `422`. Лишние поля отклоняются.

При превышении бюджета оркестратор пропускает всю очередную группу вызовов.
Если уже получен успешный результат диагностики и осталась итерация, модель
может сформировать частичный отчёт за один запрос без инструментов.
Внутренние ошибки и причины отказов не передаются отдельным полем API.
Ручной скрипт печатает частичный отчёт и возвращает код 1. В Evaluation Pipeline
статус `partial` не проходит критерий `completed`.

## Автоматические тесты

```sh
python -m pytest
python -m pytest tests/unit
python -m pytest tests/integration
```

Автоматический набор использует локальные файлы и подменяет внешние сервисы. Для него запуск Ollama или HTTP-сервера не требуется.

## Ручная диагностика

```sh
python -m scripts.check_mcp
python -m scripts.check_ollama
python -m scripts.investigate_incident
```

`check_mcp` запускает локальный MCP-сервер через stdio и проверяет чтение тестовых данных. `check_ollama` отправляет запрос настроенной чат-модели. `investigate_incident` запускает оркестратор на демонстрационном платёжном инциденте и использует обе модели Ollama и локальный MCP.

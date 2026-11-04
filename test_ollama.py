import httpx

response = httpx.post(
    "http://localhost:11434/api/chat",
    json={
        "model": "qwen3:8b",
        "messages": [
            {
                "role": "system",
                "content": "You are a Senior SRE engineer. Be concise and do not invent facts."
            },
            {
                "role": "user",
                "content": "Why can a Kubernetes Pod be Running while withdrawal orders are stuck in PROCESSING? Give three possible explanations."
            }
        ],
        "stream": False
    },
    timeout=120.0
)

response.raise_for_status()

result = response.json()

print(result["message"]["content"])
import asyncio

import httpx

from app.config import Settings
from app.llm import LLMRequest, SanitizingLLMClient, TextMessage
from app.llm.ollama import OllamaClient


async def main() -> None:
    request = LLMRequest(
        system_instructions="You are a Senior SRE engineer. Be concise and do not invent facts.",
        messages=[
            TextMessage(
                role="user",
                content=(
                    "Why can a Kubernetes Pod be Running while withdrawal orders are stuck "
                    "in PROCESSING? Give three possible explanations."
                ),
            ),
        ],
    )

    async with httpx.AsyncClient() as http_client:
        client = SanitizingLLMClient(OllamaClient(Settings(), http_client))
        response = await client.complete(request)

    print(response.message.content)


if __name__ == "__main__":
    asyncio.run(main())

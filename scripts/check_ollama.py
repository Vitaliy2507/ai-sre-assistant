import asyncio

import httpx

from app.config import Settings
from app.llm import DataSanitizer, LLMRequest, TextMessage
from app.model_clients import create_llm_client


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
        client = create_llm_client(Settings(), http_client)
        response = await client.complete(request)

    print(DataSanitizer().sanitize_text(response.message.content))


if __name__ == "__main__":
    asyncio.run(main())

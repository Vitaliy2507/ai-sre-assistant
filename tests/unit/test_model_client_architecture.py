import ast
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
FACTORY = "app/model_clients.py"
ADAPTERS = {"app/llm/ollama.py", "app/rag/embeddings.py"}
PROVIDERS = {"OllamaClient", "EmbeddingClient"}
ENDPOINTS = {"/api/chat", "/api/embed", "/api/embeddings"}


def test_production_provider_access_goes_through_client_factories() -> None:
    violations = []
    sources = [
        *ROOT.glob("*.py"),
        *(ROOT / "app").rglob("*.py"),
        *(ROOT / "scripts").rglob("*.py"),
    ]
    for path in sources:
        relative = path.relative_to(ROOT).as_posix()
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            provider_access = (
                isinstance(node, ast.ImportFrom)
                and any(alias.name in PROVIDERS for alias in node.names)
            ) or (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr in PROVIDERS
            ) or (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Name)
                and node.func.id in PROVIDERS
            )
            direct_endpoint = (
                isinstance(node, ast.Constant)
                and isinstance(node.value, str)
                and any(endpoint in node.value for endpoint in ENDPOINTS)
            )
            if provider_access and relative != FACTORY:
                violations.append(f"{relative}:{node.lineno} direct provider access")
            if direct_endpoint and relative not in ADAPTERS:
                violations.append(f"{relative}:{node.lineno} direct provider endpoint")
    assert not violations, "\n".join(violations)

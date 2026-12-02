from dataclasses import dataclass
from pathlib import Path

import yaml


@dataclass
class Runbook:
    id: str
    title: str
    service: str
    version: str
    status: str
    content: str


def load_runbooks(
    directory: str = "data/runbooks",
) -> list[Runbook]:

    runbooks = []

    for path in sorted(Path(directory).glob("*.md")):
        raw = path.read_text(encoding="utf-8")

        parts = raw.split("---", 2)

        if len(parts) != 3 or parts[0].strip():
            raise ValueError(f"Invalid runbook format: {path}")

        metadata = yaml.safe_load(parts[1])
        content = parts[2].strip()

        runbooks.append(
            Runbook(
                id=str(metadata["id"]),
                title=metadata["title"],
                service=metadata["service"],
                version=str(metadata["version"]),
                status=metadata["status"],
                content=content,
            )
        )

    return runbooks
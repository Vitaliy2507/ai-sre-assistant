import re
import sys
from pathlib import Path

import yaml
from yaml.nodes import MappingNode, ScalarNode


def _mapping_value(node: yaml.Node, key: str) -> yaml.Node:
    if isinstance(node, MappingNode):
        matches = [
            value for name, value in node.value
            if isinstance(name, ScalarNode) and name.value == key
        ]
        if len(matches) == 1:
            return matches[0]
    raise ValueError(f"Expected exactly one YAML field named {key}")


def update_dev_image_tag(source: str, sha: str) -> str:
    if not re.fullmatch(r"[0-9a-f]{40}", sha):
        raise ValueError("Expected a full application commit SHA")
    root = yaml.compose(source, Loader=yaml.SafeLoader)
    if root is None:
        raise ValueError("Expected a YAML document")
    tag = _mapping_value(_mapping_value(root, "image"), "tag")
    if not isinstance(tag, ScalarNode) or tag.style not in (None, "'", '"'):
        raise ValueError("Expected image.tag to be a plain or quoted scalar")

    original = yaml.safe_load(source)
    if not isinstance(original["image"]["tag"], str):
        raise ValueError("Expected image.tag to be a string")
    if original["image"]["tag"] == sha:
        return source

    start, end = tag.start_mark.index, tag.end_mark.index
    old_scalar = source[start:end]
    quote = tag.style or ""
    if old_scalar != f"{quote}{tag.value}{quote}":
        raise ValueError("Expected an inline image.tag scalar without YAML properties")
    # Quote plain tags too, so a SHA consisting only of digits remains a string.
    quote = quote or '"'
    updated = f"{source[:start]}{quote}{sha}{quote}{source[end:]}"
    expected = original | {"image": original["image"] | {"tag": sha}}
    if yaml.safe_load(updated) != expected:
        raise ValueError("YAML update changed a value outside image.tag")
    return updated


def main(path: Path, sha: str) -> None:
    if path.is_symlink() or not path.is_file():
        raise ValueError("Expected a regular DEV values file")
    original = path.read_bytes()
    updated = update_dev_image_tag(original.decode("utf-8"), sha).encode("utf-8")
    if updated != original:
        path.write_bytes(updated)


if __name__ == "__main__":
    main(Path(sys.argv[1]), sys.argv[2])

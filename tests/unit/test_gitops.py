import pytest
import yaml

from app.gitops import main, update_dev_image_tag


OLD_SHA = "1" * 39 + "a"
NEW_SHA = "2" * 40


@pytest.mark.parametrize("quote", ["", "'", '"'])
def test_update_changes_only_dev_tag_even_with_comments_and_other_tags(quote: str) -> None:
    source = (
        f"# DEV configuration\nimage: {{tag: {quote}{OLD_SHA}{quote}, pullPolicy: IfNotPresent}}\n"
        f"config:\n  tag: {OLD_SHA}\n  replicaCount: 1\n"
    )
    updated = update_dev_image_tag(source, NEW_SHA)

    new_quote = quote or '"'
    assert updated == source.replace(
        f"tag: {quote}{OLD_SHA}{quote},", f"tag: {new_quote}{NEW_SHA}{new_quote},", 1
    )
    assert yaml.safe_load(updated)["image"]["tag"] == NEW_SHA
    assert update_dev_image_tag(updated, NEW_SHA) == updated


def test_cli_helper_leaves_current_file_unwritten(tmp_path, monkeypatch) -> None:
    path = tmp_path / "values.yaml"
    path.write_bytes(f'image:\r\n  tag: "{NEW_SHA}" # keep\r\n'.encode())
    original = path.read_bytes()

    def unexpected_write(*args):
        pytest.fail("The current DEV values file must not be rewritten")

    monkeypatch.setattr(type(path), "write_bytes", unexpected_write)
    main(path, NEW_SHA)
    assert path.read_bytes() == original


@pytest.mark.parametrize(
    "source",
    [
        "image: {}\n",
        "image: {tag: 123}\n",
        "image: {tag: old, tag: duplicate}\n",
        "image: {tag: old}\nimage: {tag: duplicate}\n",
        "defaults: &image {tag: old}\nimage: *image\n",
    ],
)
def test_rejects_missing_ambiguous_or_shared_tag(source: str) -> None:
    with pytest.raises(ValueError):
        update_dev_image_tag(source, NEW_SHA)


def test_rejects_short_sha() -> None:
    with pytest.raises(ValueError, match="full application commit SHA"):
        update_dev_image_tag("image: {tag: old}\n", "abcdef0")

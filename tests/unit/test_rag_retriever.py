import pytest

from app.rag.retriever import cosine_similarity


@pytest.mark.parametrize(
    "vector_a, vector_b, expected",
    [
        ([1, 0], [1, 0], 1.0),
        ([1, 0], [0, 1], 0.0),
        ([1, 0], [-1, 0], -1.0),
        ([0, 0], [1, 0], 0.0),
    ],
)
def test_cosine_similarity(vector_a, vector_b, expected):
    result = cosine_similarity(vector_a, vector_b)

    assert result == pytest.approx(expected)

def test_vector_dimensions_mismatch():
    with pytest.raises(ValueError, match="Vector dimensions mismatch"):
        cosine_similarity([1, 0], [1, 0, 1])
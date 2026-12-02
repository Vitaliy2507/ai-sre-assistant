from app.mcp_server import search_logs_by_filters


def test_exactly_24_hours():
    result = search_logs_by_filters(
        "2026-10-30T12:00:00",
        "2026-10-31T12:00:00"
    )
    assert "maximum time range" not in result

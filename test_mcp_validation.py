from app.mcp_server import search_logs_by_filters


def test_invalid_timestamp():
    result = search_logs_by_filters(
        "invalid-date",
        "2026-10-31T12:00:00"
    )
    assert "Error" in result


def test_start_after_end():
    result = search_logs_by_filters(
        "2026-10-31T13:00:00",
        "2026-10-31T12:00:00"
    )
    assert "earlier than end_time" in result


def test_range_exceeds_24_hours():
    result = search_logs_by_filters(
        "2026-10-30T12:00:00",
        "2026-10-31T13:00:00"
    )
    assert "24 hours" in result


def test_exactly_24_hours():
    result = search_logs_by_filters(
        "2026-10-30T12:00:00",
        "2026-10-31T12:00:00"
    )
    assert "maximum time range" not in result
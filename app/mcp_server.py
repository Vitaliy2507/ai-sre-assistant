import json
from pathlib import Path
from datetime import datetime, timedelta
from mcp.server.fastmcp import FastMCP

mcp = FastMCP("AI SRE Tools")
log_file = Path(__file__).resolve().parent.parent / "data" / "logs.json"

@mcp.tool(
    name="search_logs", 
    description="Search logs for a specific correlation ID")
def search_logs(correlation_id: str) -> str:
    with open(log_file, "r") as f:
        logs = json.load(f)
    matching_logs = [
        log for log in logs
        if log["correlation_id"] == correlation_id
    ]
    if not matching_logs:
        return f"No logs found for correlation ID: {correlation_id}"
    return "\n".join(
        f"{log['timestamp']} - {log['service']} - "
        f"{log['level']} - {log['message']}"
        for log in matching_logs
    )

@mcp.tool(
    name="search_logs_by_service",
    description="Search logs for a specific service"
)
def search_logs_by_service(service: str) -> str:
    with open(log_file, "r") as f:
        logs = json.load(f)

    matching_logs = [
        log for log in logs
        if log["service"] == service
    ]

    if not matching_logs:
        return f"No logs found for service: {service}"

    return "\n".join(
        f"{log['timestamp']} - {log['service']} - "
        f"{log['level']} - {log['message']}"
        for log in matching_logs
    )

@mcp.tool(
    name="search_logs_by_filters",
    description=(
        "Search logs by service, time range and log level. "
        "Use ISO 8601 timestamps, for example 2026-10-31T10:00:00. "
        "All filters are optional except time range. "
        "Maximum time range is 24 hours."
    )
)
def search_logs_by_filters(
    start_time: str,
    end_time: str,
    service: str = "",
    level: str = ""
) -> str:
    # 1. Validate timestamp format
    try:
        start = datetime.fromisoformat(start_time)
        end = datetime.fromisoformat(end_time)
    except (ValueError, TypeError):
        return "Error: timestamps must use valid ISO 8601 format"
    # 2. Validate timezone consistency
    if (start.utcoffset() is None) != (end.utcoffset() is None):
        return "Error: both timestamps must have consistent timezone information"
    # 3. Validate time range
    if start > end:
        return "Error: start_time must be earlier than end_time"
    # 4. Limit time range to 24 hours
    if end - start > timedelta(hours=24):
        return "Error: maximum time range is 24 hours"
    # 5. Load logs
    with open(log_file, "r") as f:
        logs = json.load(f)
    # 6. Apply filters
    matching_logs = []
    for log in logs:
        log_time = datetime.fromisoformat(log["timestamp"])
        if not start <= log_time <= end:
            continue
        if service and log["service"] != service:
            continue
        if level and log["level"] != level.upper():
            continue
        matching_logs.append(log)
    # 7. Return results
    if not matching_logs:
        return "No logs found for the specified filters"
    return "\n".join(
        f"{log['timestamp']} - {log['service']} - "
        f"{log['level']} - {log['message']}"
        for log in matching_logs
    )

@mcp.tool(
    name="get_incident_context",
    description=(
        "Get complete structured incident context by correlation ID, "
        "including services, event counts and chronological timeline. "
        "Prefer this tool as the first diagnostic tool when investigating "
        "a transaction by correlation ID. "
        "Do not call search_logs for the same correlation ID before or "
        "after this tool, because it returns the same underlying log events."
    )
)
def get_incident_context(correlation_id: str) -> str:
    with open(log_file, "r") as f:
        logs = json.load(f)

    matching_logs = [
        log for log in logs
        if log["correlation_id"] == correlation_id
    ]

    if not matching_logs:
        return f"No incident context found for: {correlation_id}"

    matching_logs.sort(key=lambda log: log["timestamp"])

    services = sorted({
        log["service"] for log in matching_logs
    })

    return json.dumps({
        "correlation_id": correlation_id,
        "services": services,
        "total_events": len(matching_logs),
        "errors": sum(
            log["level"] == "ERROR" for log in matching_logs
        ),
        "warnings": sum(
            log["level"] == "WARNING" for log in matching_logs
        ),
        "timeline": matching_logs
    }, ensure_ascii=False, indent=2)

if __name__ == "__main__":
    mcp.run()
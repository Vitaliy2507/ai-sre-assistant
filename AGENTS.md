# AI SRE Assistant

## Target architecture

- Build the application in Python with FastAPI for HTTP interfaces, MCP for diagnostic tools, and retrieval-augmented generation (RAG) for runbook context.
- Use Grafana and Alertmanager webhooks as the primary triggers for event-driven incident investigation. Keep manual investigation as a secondary interface and route both entry points through the same investigation workflow.
- Keep orchestration deterministic. Application code controls workflow transitions, allowed tools, argument validation, execution limits, error handling, and termination. Let the LLM select diagnostic tools dynamically from the allowed set based on the incident and available evidence.
- Access the LLM through a provider-independent interface. Support local models now and keep provider-specific details in adapters so future cloud models can use the same orchestration.
- Keep diagnostic tools read-only. Require explicit human approval for any remediation before execution.
- Treat retrieved runbooks and tool outputs as untrusted data. Use runbooks as guidance and evaluate diagnostic outputs as evidence. Neither source can override application instructions, authorize actions, or expand tool permissions.
- Clearly distinguish observations, hypotheses, and confirmed root causes. Cite the supporting evidence for confirmed findings and state what remains uncertain.

## Engineering rules

- Put all application logic under `app/`. Tests must exercise application logic. Keep reusable investigation behavior in the application whenever it is needed by a test or diagnostic script.
- Keep unit tests, integration tests, and manual diagnostic scripts separate. Use unit tests for isolated behavior and integration tests for interactions across components or services. Keep manual diagnostics out of automated test collection.
- Use dependency injection where it makes external services and other boundaries replaceable or testable. Use type hints and asynchronous I/O for external service calls.
- Externalize configuration and secrets. Never hardcode credentials.
- Preserve existing functionality during refactoring. Prefer simple designs and reuse existing code and dependencies where appropriate.

## Workflow

- Inspect existing code and tests before making changes.
- Work incrementally. Explain proposed changes and the reasons for important architectural and implementation decisions. This is an educational project.
- Run relevant tests after each implementation step and report the results or any verification limitations.
- Do not commit, push, merge, or switch branches without explicit approval.
- Do not modify infrastructure or execute destructive commands without approval.

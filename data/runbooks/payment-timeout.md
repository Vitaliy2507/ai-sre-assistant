---
id: RB-001
title: Payment Service Timeout
service: payment-service
version: 1.0
status: approved
---

# Payment Service Timeout

## Symptoms

- Increased payment processing latency.
- Transaction timeout errors.
- Pending payment confirmations.

## Investigation steps

1. Retrieve incident context using the correlation ID.
2. Check payment-service logs for timeout errors.
3. Identify affected downstream services.
4. Check downstream service availability and latency.
5. Check Kubernetes pod health and resource utilization.
6. Verify transaction status before recommending a retry.

## Safety rules

- Do not restart services automatically.
- Do not retry financial transactions automatically.
- Do not assume the root cause without supporting evidence.
- Report unavailable diagnostic capabilities.
- Require human approval for remediation.
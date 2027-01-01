Agents calling flaky external APIs should use bounded exponential backoff strictly for transient errors while failing fast on schema or auth errors.

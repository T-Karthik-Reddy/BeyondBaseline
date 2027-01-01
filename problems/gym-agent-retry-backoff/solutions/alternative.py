def call_with_retry(fn, max_retries: int = 3, base_delay: float = 0.5, max_delay: float = 4.0):
    recorded = []
    delay = base_delay
    for i in range(max_retries + 1):
        try:
            return fn(), recorded
        except (TimeoutError, ConnectionError):
            if i >= max_retries:
                raise
            recorded.append(min(max_delay, delay))
            delay *= 2.0

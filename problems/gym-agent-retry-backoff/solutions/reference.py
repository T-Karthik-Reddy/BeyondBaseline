def call_with_retry(fn, max_retries: int = 3, base_delay: float = 0.5, max_delay: float = 4.0):
    delays = []
    for attempt in range(max_retries + 1):
        try:
            return fn(), delays
        except (TimeoutError, ConnectionError):
            if attempt == max_retries:
                raise
            delays.append(min(max_delay, base_delay * (2 ** attempt)))

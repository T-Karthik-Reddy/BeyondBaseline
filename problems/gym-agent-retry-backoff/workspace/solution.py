def call_with_retry(fn, max_retries: int = 3, base_delay: float = 0.5, max_delay: float = 4.0):
    # TODO: Retry only transient errors, cap delay at max_delay, record delays
    return fn(), []

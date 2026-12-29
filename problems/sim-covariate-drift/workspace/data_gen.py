import numpy as np
import pandas as pd

KNOWN_CATEGORIES = ["retail", "grocery", "travel", "utilities"]


def build_reference_batch(seed: int = 1111, n: int = 400) -> pd.DataFrame:
    """Generate clean baseline transaction data."""
    rng = np.random.default_rng(seed)
    cats = rng.choice(KNOWN_CATEGORIES, size=n, p=[0.35, 0.30, 0.20, 0.15])
    amount = rng.lognormal(mean=3.4, sigma=0.55, size=n)
    account_age = rng.uniform(30.0, 1200.0, size=n)
    velocity = rng.poisson(lam=1.6, size=n).astype(np.float64) + rng.uniform(0.0, 0.4, size=n)

    cat_risk = np.array([
        -0.9 if c == "retail" else (-0.6 if c == "grocery" else (0.6 if c == "travel" else 0.9))
        for c in cats
    ])
    logit = (
        0.025 * (amount - 35.0)
        - 0.0028 * account_age
        + 0.75 * velocity
        + cat_risk
        - 0.3
    )
    probs = 1.0 / (1.0 + np.exp(-logit))
    labels = (rng.random(n) < probs).astype(np.int64)

    return pd.DataFrame({
        "amount": amount,
        "account_age_days": account_age,
        "velocity_1h": velocity,
        "merchant_cat": cats,
        "risk_label": labels,
    })


def build_drifted_batch(seed: int = 1111, n: int = 240) -> pd.DataFrame:
    """Generate severely drifted production batch with NaNs and unseen categories."""
    rng = np.random.default_rng(seed + 500)
    cat_choices = ["retail", "crypto_exchange", "p2p_offshore", "darknet_voucher", None]
    cats = rng.choice(cat_choices, size=n, p=[0.15, 0.35, 0.25, 0.15, 0.10])
    amount = rng.lognormal(mean=5.3, sigma=0.7, size=n)
    # Inject NaNs
    nan_mask = rng.random(n) < 0.10
    amount[nan_mask] = np.nan
    account_age = rng.uniform(1.0, 120.0, size=n)
    velocity = rng.poisson(lam=6.5, size=n).astype(np.float64)

    return pd.DataFrame({
        "amount": amount,
        "account_age_days": account_age,
        "velocity_1h": velocity,
        "merchant_cat": cats,
    })


def build_streaming_batches(seed: int = 1111, n_batches: int = 35, batch_size: int = 150) -> list[pd.DataFrame]:
    """Generate online streaming batches containing 400+ novel category values."""
    rng = np.random.default_rng(seed + 777)
    novel_pool = [f"novel_vendor_{i}" for i in range(420)]
    batches = []
    for b in range(n_batches):
        if b % 5 == 0:
            cats = rng.choice(novel_pool, size=batch_size)
            amt = rng.lognormal(mean=4.8, sigma=0.6, size=batch_size)
            vel = rng.poisson(lam=4.0, size=batch_size).astype(np.float64)
        else:
            cats = rng.choice(KNOWN_CATEGORIES + novel_pool[:40], size=batch_size)
            amt = rng.lognormal(mean=3.4, sigma=0.55, size=batch_size)
            vel = rng.poisson(lam=1.6, size=batch_size).astype(np.float64)
        batches.append(pd.DataFrame({
            "amount": amt,
            "account_age_days": rng.uniform(30.0, 1200.0, size=batch_size),
            "velocity_1h": vel,
            "merchant_cat": cats,
        }))
    return batches

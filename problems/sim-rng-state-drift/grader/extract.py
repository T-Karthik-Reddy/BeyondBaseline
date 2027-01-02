import json

from trainer import run_pipeline


def run_extract(seed: int = 907):
    n_samples = 24
    val_frac = 0.25
    batch_size = 4
    num_batches = 4
    out = run_pipeline(
        n_samples=n_samples,
        val_frac=val_frac,
        batch_size=batch_size,
        num_batches=num_batches,
        seed=seed,
    )
    out_repeat = run_pipeline(
        n_samples=n_samples,
        val_frac=val_frac,
        batch_size=batch_size,
        num_batches=num_batches,
        seed=seed,
    )
    return {
        "n_samples": n_samples,
        "num_batches": num_batches,
        "out": out,
        "deterministic": out == out_repeat,
    }


if __name__ == "__main__":
    print(json.dumps(run_extract()))

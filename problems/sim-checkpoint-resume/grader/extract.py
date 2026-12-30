import json

from checkpoint import restore_checkpoint, save_checkpoint
from task import make_task
from trainer import Trainer


def run_extract(seed: int = 909):
    X, y = make_task(seed)

    def new():
        return Trainer(X, y, batch_size=8, seed=seed)

    def resume(checkpoint, steps):
        return restore_checkpoint(new(), checkpoint).train(steps).weights.tolist()

    resumed = {}
    for stop in (4, 12, 27, 45):
        resumed[str(stop)] = resume(save_checkpoint(new().train(stop)), 60 - stop)

    many = new()
    for steps in (7, 13, 5, 20, 15):
        many = restore_checkpoint(new(), save_checkpoint(many.train(steps)))

    first = new().train(27)
    saved = save_checkpoint(first)
    first.train(9)
    return {
        "full": new().train(60).weights.tolist(),
        "split_calls": new().train(10).train(20).train(30).weights.tolist(),
        "resumed": resumed,
        "many": many.weights.tolist(),
        "snapshot": [resume(saved, 33), resume(saved, 33)],
        "original_continues": first.train(24).weights.tolist(),
    }


if __name__ == "__main__":
    print(json.dumps(run_extract()))

def save_checkpoint(trainer):
    return {
        "step": trainer.step,
        "weights": trainer.weights,
        "optimizer": trainer.optimizer.state_dict(),
        "loader": trainer.loader.state_dict(),
    }


def restore_checkpoint(trainer, checkpoint):
    """Load a checkpoint into a new trainer that has the same data and settings."""
    trainer.step = checkpoint["step"]
    trainer.weights = checkpoint["weights"]
    trainer.optimizer.load_state_dict(checkpoint["optimizer"])
    trainer.loader.load_state_dict(checkpoint["loader"])
    return trainer

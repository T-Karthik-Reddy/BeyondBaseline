import pickle


def save_checkpoint(trainer):
    return pickle.dumps((trainer.step, trainer.weights, trainer.optimizer.state_dict(), trainer.loader.state_dict()))


def restore_checkpoint(trainer, checkpoint):
    trainer.step, trainer.weights, optimizer, loader = pickle.loads(checkpoint)
    trainer.optimizer.load_state_dict(optimizer)
    trainer.loader.load_state_dict(loader)
    return trainer

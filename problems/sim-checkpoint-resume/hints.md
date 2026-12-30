## Hint 1: Conceptual
List everything that changes from one step to the next: the weights, and what else? Each item must be in the checkpoint, or the resumed run takes a different path.

## Hint 2: Diagnostic
`trainer.history` records the learning rate and the rows of every step. Compare an uninterrupted run with a resumed one: the first difference points to the cause. If the history matches and the weights do not, look at the optimizer.

## Hint 3: Implementation
- Save `velocity` in the optimizer and `cursor` in the loader.
- Use `self.step`, not the loop variable, for the learning rate.
- Copy the state with `copy.deepcopy` when you save **and** when you restore. To test this, keep training the first trainer before you restore from its checkpoint.

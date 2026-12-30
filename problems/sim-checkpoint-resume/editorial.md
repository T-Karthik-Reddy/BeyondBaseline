# Editorial: The Training Run That Changed After a Restart

A checkpoint must hold everything that changes during training. The weights are only one part of it.

**Momentum was lost (`optimizer.py`).** The velocity started again at zero, so the first steps after each resume were too small. With Adam the effect is worse, because its step counter and running averages restart too.

**The epoch restarted (`loader.py`).** Only the epoch number was saved. After a resume in the middle of an epoch, the first rows were used twice in the same epoch. On machines that stop often, the last rows of the data may never be used at all.

**The schedule restarted (`trainer.py`).** The learning rate came from the loop variable, which starts at 0 on each call. Every resume went through warmup again.

**The checkpoint was not a snapshot (`checkpoint.py`).** It held references to arrays that training updates in place, so the "saved" weights kept changing. This one is easy to miss, because a job that is really stopped writes the file to disk and hides it. It shows up when you keep the best checkpoint in memory and restore it at the end.

## Why the test matters
Checking the weights right after loading passes with every one of these bugs. The useful test compares the **end** of an interrupted run with the end of an uninterrupted one, stops in the middle of an epoch, and lets the first trainer continue before restoring. One such test catches all four.

## In practice
Real training has more state to save: random number generators for dropout and augmentation, the loss scaler for mixed precision, and any moving average of the weights.

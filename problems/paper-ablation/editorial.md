## What the one-at-a-time study says
- **`hidden`** and **`scale`** are needed. Accuracy falls by more than 20 points without either one.
- **`smooth`** changes nothing at all. This model predicts with the sign of its output, and shrinking every target by 10% shrinks the output without changing its sign.
- **`ridge`** and **`noise`** both look slightly **harmful**. Without either one, accuracy goes up by a point or two.

It is tempting to delete both. That would cost about 14 points.

## Why the pair matters
`ridge` and `noise` do the same job: they stop the 90 hidden units from memorising 110 training rows. Adding random noise to the inputs of a linear layer has nearly the same effect as a penalty on its weights, which Chris Bishop showed in *Training with Noise is Equivalent to Tikhonov Regularization* (1995).

With both switched on, the model is held back a little too much, so removing one helps. With both off, nothing stops the overfitting. Removing one part at a time can never show this.

## The verdict on the paper
Three parts are enough: `hidden`, `scale` and `ridge`. "All five parts are essential" does not hold.

## Habits worth keeping
- **Pair the seeds.** Each seed has its own data, and some data is simply harder. Subtracting within a seed removes that.
- **Use several seeds.** A one-point effect is easily lost, or invented, in a single run.
- **Test pairs when two parts have similar jobs.** With many parts you cannot test every subset, so choose the pairs you suspect.
- **Confirm on new seeds.** Searching 32 versions and keeping the best one makes its score look a little too good.

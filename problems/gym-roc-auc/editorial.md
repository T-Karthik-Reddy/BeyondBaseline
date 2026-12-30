# Editorial: ROC AUC & Average Precision with Ties

Group the rows by score. Let `pos[g]` and `neg[g]` be the counts in group `g`, from the lowest score to the highest.

**AUC** counts the pairs each positive wins: every negative in a lower group, plus half of the negatives in its own group. Dividing by `P · N` gives the probability. This is the Mann-Whitney U statistic, and sorting makes it `O(n log n)`.

**AP** needs one precision and recall value per distinct score, read from the highest score down.

## Why ties matter
Models often return tied scores: a small decision tree has few leaves, and rounded or quantized scores collide. Code that walks through the rows one at a time gives a different answer for each row order. If the positives happen to come first in the file, a useless model looks excellent.

## Which one to report
With rare positives, AUC can look high while most alerts are wrong, because the large number of negatives hides the false positives. A random model scores `0.5` on AUC, but only the share of positives on AP. Always compare AP with that baseline.

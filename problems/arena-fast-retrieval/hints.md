## Hint 1: Conceptual
Where do 2,000 KB come from? 4,000 documents x 64 numbers x 8 bytes. You can use fewer bytes for each number, or fewer numbers for each document.

## Hint 2: Diagnostic
Look at the singular values of the document matrix. If they fall sharply after some point, the remaining dimensions are mostly noise.

## Hint 3: Implementation
Project the documents onto the top singular vectors and store the result as `int8` with one scale per dimension. Score all queries with one matrix product, and use `np.argpartition` instead of a full sort.

## Hint 1
Write one small helper that returns the scores of a version as an array, with one score per seed. Every cost is then a difference of two arrays, which keeps the seeds paired.
## Hint 2
The `extra` of a pair simplifies. With scores `full`, `no_a`, `no_b` and `neither`, it is `no_a + no_b - full - neither`. Compute it per seed first, then pass the array to `paired_interval`.
## Hint 3
`itertools.combinations(parts, k)` gives every subset of size `k` in the right order. Go through the sizes from 0 upwards, and stop at the first size where something is good enough.

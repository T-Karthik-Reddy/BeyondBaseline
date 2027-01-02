## Hint 1
For the bootstrap, first compute one number per row: `(pred_b == y)` minus `(pred_a == y)`. Every row is then -1, 0 or 1, and resampling that single array keeps the models paired.
## Hint 2
`math.comb` works with whole numbers of any size. Add up the combinations first and divide by `2 ** n` at the end, so nothing overflows.
## Hint 3
For Holm, loop over `np.argsort(p_values)` and keep a running maximum. Write each result back to its original position.

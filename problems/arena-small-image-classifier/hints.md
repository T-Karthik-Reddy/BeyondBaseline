## Hint 1: Conceptual
A linear model on raw pixels only reaches about 0.53. The same shape lights up different pixels when it moves, so look for features that do not depend on the position.

## Hint 2: Diagnostic
What happens to the size of the Fourier coefficients of an image when the image is shifted? What does a list of row sums look like after sorting?

## Hint 3: Implementation
Use `np.log1p(np.abs(np.fft.rfft2(images)))` as features, add the sorted row sums and column sums, standardize everything, and train a logistic regression. Store only the weights, as `float32`.

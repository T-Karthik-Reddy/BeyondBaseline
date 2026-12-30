# Editorial: 2D Convolution, Forward & Backward

Treat the layer as a matrix product between patches and filters. The forward pass reads each patch once; the backward pass writes to the same places.

- **`db`**: the bias is added to every output, so its gradient is the sum over images and positions.
- **`dw`**: each output adds its gradient times the patch it saw.
- **`dx`**: each output adds its gradient times the filter to the patch it saw. Overlapping patches add up.

## Common mistakes
- Assigning with `=` instead of `+=` in `dx`. This passes when the stride equals the filter size, because patches do not overlap there.
- Returning `dx` with the padding still attached.
- Rebuilding the input size from the output size. With `H=6`, `KH=3` and `stride=2`, the last row is never used. Its gradient is zero, but it must still be in `dx`.

## Speed
Looping over output positions costs `OH · OW` steps in Python. Looping over filter positions costs only `KH · KW` steps, usually 9, with every image and position handled in one NumPy call. The alternative solution does this.

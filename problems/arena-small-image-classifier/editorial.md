# Editorial: Small Image Classifier

The starter needs 2 MB because it handles movement by remembering many positions of each shape. Handling movement **in the features** makes that unnecessary.

| Approach | Accuracy | Model size |
|---|---:|---:|
| Nearest training image | 0.94 | 2,309 KB |
| Linear model on pixels | 0.53 | ~10 KB |
| Linear model on Fourier magnitudes | 0.91 | a few KB |
| The same, plus sorted row and column sums | 0.97 | 4 KB |

**Fourier magnitudes** stay nearly the same when a shape moves, because movement mostly changes the phase. They lose some detail, which is why they stop at about 0.91.

**Sorted row and column sums** also ignore the position. They separate shapes that concentrate ink in a few lines, such as the bars, from shapes that spread it out.

A small convolutional network learns similar features by itself. When you already know what should not matter, building it in is cheaper than learning it.

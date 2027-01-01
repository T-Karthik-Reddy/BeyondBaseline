## Hint 1
Broadcast `boxes_a[:, None, :]` against `boxes_b[None, :, :]` to compute `inter_w = max(0, min(x2) - max(x1))`.

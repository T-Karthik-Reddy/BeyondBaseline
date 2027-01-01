By Gibbs' inequality, `KL(P || Q) >= 0` with equality iff `P == Q`. Clamping avoids `log(0) = -inf` and `0 * (-inf) = NaN`.

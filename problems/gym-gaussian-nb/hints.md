## Hint 1
For each class `c`, `log_lik = -0.5 * sum(log(2 * pi * var_c) + (x - mu_c)^2 / var_c)`.
## Hint 2
Normalize each row by subtracting `max_row + log(sum(exp(row - max_row)))`.

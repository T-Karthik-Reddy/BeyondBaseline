## Hint 1
Shuffle `np.unique(users)`, split the users with `np.array_split`, then turn each group of users into rows with `np.isin`.
## Hint 2
Compute the mean and standard deviation inside the loop over folds, from `X[train]`. Apply the same two arrays to `X[test]`.
## Hint 3
In `choose`, apply the limits before you look for the best score. A model that cannot ship must not raise the bar for the others.

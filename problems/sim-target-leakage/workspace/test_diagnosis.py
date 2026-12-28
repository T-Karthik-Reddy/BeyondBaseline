"""Write behavioral checks that PASS on a clean repo and FAIL on each leaky mutant."""


def check_pipeline(build_dataset, split_train_test, fit_and_evaluate, feature_cols):
    df = build_dataset(seed=707)
    train_df, test_df = split_train_test(df, test_frac=0.25, seed=707)
    result = fit_and_evaluate(df, seed=707)

    # Starter check only inspects accuracy (will NOT catch the 3 leakage bugs!)
    assert result["accuracy"] > 0.60, "Accuracy unexpectedly low"
    _ = (train_df, test_df, feature_cols)

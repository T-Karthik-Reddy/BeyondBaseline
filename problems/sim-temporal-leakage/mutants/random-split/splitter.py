import pandas as pd


def split_train_test(df: pd.DataFrame, test_frac: float = 0.25, seed: int = 101):
    # MUTANT (random-split): randomly shuffles timestamps across train and test!
    shuffled = df.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    n_test = max(1, int(len(shuffled) * test_frac))
    test_df = shuffled.iloc[:n_test].reset_index(drop=True)
    train_df = shuffled.iloc[n_test:].reset_index(drop=True)
    return train_df, test_df

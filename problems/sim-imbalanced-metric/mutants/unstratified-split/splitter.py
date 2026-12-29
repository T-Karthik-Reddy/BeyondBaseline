import pandas as pd


def split_data(df: pd.DataFrame, seed: int = 303):
    _ = seed
    # MUTANT (unstratified-split): sequential slicing breaks rare-class balance!
    n = len(df)
    n_train = int(0.6 * n)
    n_val = int(0.2 * n)
    train_df = df.iloc[:n_train].reset_index(drop=True)
    val_df = df.iloc[n_train : n_train + n_val].reset_index(drop=True)
    test_df = df.iloc[n_train + n_val :].reset_index(drop=True)
    return train_df, val_df, test_df

import pandas as pd
from sklearn.model_selection import train_test_split


def split_data(df: pd.DataFrame, seed: int = 303):
    train_df, temp_df = train_test_split(
        df,
        test_size=0.4,
        stratify=df["is_fraud"],
        random_state=seed,
    )
    val_df, test_df = train_test_split(
        temp_df,
        test_size=0.5,
        stratify=temp_df["is_fraud"],
        random_state=seed,
    )
    return (
        train_df.reset_index(drop=True),
        val_df.reset_index(drop=True),
        test_df.reset_index(drop=True),
    )

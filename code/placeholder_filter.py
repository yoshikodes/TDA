"""Remove Course-Skill Atlas rows carrying the atlas's placeholder ability profile.

The atlas assigns a single constant 52-ability vector to curricula whose syllabi matched no O*NET
detailed work activity at similarity >= 0.50 (and to a few whose only match is an activity without
an ability profile). That vector is the most frequent exact row in the raw abilities table. It is
mean-imputation, not measurement, so these rows are treated as missing and dropped before any
standardization or analysis.
"""

import pandas as pd


def _row_hashes(frame: pd.DataFrame, feature_cols: list) -> pd.Series:
    return pd.util.hash_pandas_object(frame[feature_cols].round(10), index=False)


def drop_placeholder(df: pd.DataFrame, abilities: pd.DataFrame) -> pd.DataFrame:
    """Return `df` without rows whose 52 ability values equal the modal vector of the raw abilities table."""
    feats = [c for c in abilities.columns if c != "id"]
    counts = _row_hashes(abilities, feats).value_counts()
    modal, n_modal = counts.index[0], int(counts.iloc[0])
    if n_modal / len(abilities) < 0.05:
        raise RuntimeError(f"Modal ability vector covers only {n_modal} rows; placeholder assumption does not hold.")
    mask = (_row_hashes(df, feats).values == modal)
    print(f"Placeholder filter: modal ability vector in {n_modal} of {len(abilities)} raw rows; "
          f"removing {int(mask.sum())} of {len(df)} merged rows")
    return df.loc[~mask].copy()

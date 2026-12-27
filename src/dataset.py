import numpy as np


def dataset(df, start, end, L, H):

    values = df.iloc[start:end].to_numpy()
    target = df["OT"].iloc[start:end].to_numpy()

    X, y = [], []
    for i in range(len(values) - L - H + 1):
        X.append(values[i : i + L])
        y.append(target[i + L : i + L + H])

    return np.array(X), np.array(y)

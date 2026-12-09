from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline


def load_data():
    train = pd.read_csv("data/train.csv")
    test = pd.read_csv("data/test.csv")

    X_train = train.drop(columns="diagnosis")
    y_train = train["diagnosis"]

    X_test = test.drop(columns="diagnosis")
    y_test = test["diagnosis"]

    return X_train, X_test, y_train, y_test


def validate_data(X_train, X_test, y_train, y_test):

    assert X_train.shape == (455, 30)
    assert X_test.shape == (114, 30)

    assert X_train.columns.equals(X_test.columns)

    assert X_train.isnull().sum().sum() == 0
    assert X_test.isnull().sum().sum() == 0

    assert np.isfinite(X_train.to_numpy()).all()
    assert np.isfinite(X_test.to_numpy()).all()

    assert X_train.duplicated().sum() == 0
    assert X_test.duplicated().sum() == 0

    assert len(X_train.merge(X_test)) == 0

    assert set(y_train.unique()) == {0, 1}
    assert set(y_test.unique()) == {0, 1}


def build_pipeline(model, scale=True):

    steps = []

    if scale:
        steps.append(("scaler", StandardScaler()))

    steps.append(("model", model))

    return Pipeline(steps)


def main():

    X_train, X_test, y_train, y_test = load_data()

    validate_data(X_train, X_test, y_train, y_test)

    print("\n=== VERI ON ISLEME KONTROLU ===")

    print("Egitim verisi:", X_train.shape)
    print("Test verisi:", X_test.shape)

    print("\nEksik veri kontrolu: Basarili")
    print("Tekrarlanan veri kontrolu: Basarili")
    print("Degisken kontrolu: Basarili")
    print("Egitim-test ayrimi kontrolu: Basarili")

    print("\n=== EGITIM VERISI SINIF DAGILIMI ===")
    print("Benign:", (y_train == 0).sum())
    print("Malign:", (y_train == 1).sum())

    print("\n=== TEST VERISI SINIF DAGILIMI ===")
    print("Benign:", (y_test == 0).sum())
    print("Malign:", (y_test == 1).sum())

    print("\n=== SINIF KODLAMASI ===")
    print("0 = Benign")
    print("1 = Malign")

    print("\n=== STANDARDIZASYON ===")
    print("StandardScaler pipeline icinde uygulanacak.")
    print("Test verisi model seciminde kullanilmayacak.")

    print("\n=== ON ISLEME HAZIRLIGI TAMAMLANDI ===")


if __name__ == "__main__":
    main()

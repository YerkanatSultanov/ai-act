"""Общие фикстуры для тестов."""

import os
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))


@pytest.fixture
def sample_raw_df() -> pd.DataFrame:
    """Маленький синтетический датасет в формате UCI Adult."""
    rng = np.random.default_rng(42)
    n = 200
    sex = rng.choice(["Male", "Female"], size=n, p=[0.67, 0.33])
    race = rng.choice(
        ["White", "Black", "Asian-Pac-Islander", "Amer-Indian-Eskimo", "Other"],
        size=n,
        p=[0.85, 0.10, 0.03, 0.01, 0.01],
    )
    income = []
    for s, r in zip(sex, race):
        # асимметрия — мужчины и White чаще >50K (создаём bias)
        p = 0.30
        if s == "Male":
            p += 0.20
        if r == "White":
            p += 0.10
        income.append(">50K" if rng.random() < p else "<=50K")
    return pd.DataFrame(
        {
            "age": rng.integers(17, 90, size=n),
            "workclass": rng.choice(["Private", "Self-emp-not-inc", "Local-gov"], size=n),
            "fnlwgt": rng.integers(10000, 500000, size=n),
            "education": rng.choice(["Bachelors", "HS-grad", "Masters", "Some-college"], size=n),
            "education_num": rng.integers(1, 17, size=n),
            "marital_status": rng.choice(["Married-civ-spouse", "Never-married", "Divorced"], size=n),
            "occupation": rng.choice(["Exec-managerial", "Sales", "Prof-specialty", "Craft-repair"], size=n),
            "relationship": rng.choice(["Husband", "Not-in-family", "Wife", "Own-child"], size=n),
            "race": race,
            "sex": sex,
            "capital_gain": rng.integers(0, 50000, size=n),
            "capital_loss": rng.integers(0, 5000, size=n),
            "hours_per_week": rng.integers(1, 100, size=n),
            "native_country": rng.choice(["United-States", "Mexico", "Canada"], size=n),
            "income": income,
        }
    )


@pytest.fixture
def sample_clean_df(sample_raw_df) -> pd.DataFrame:
    df = sample_raw_df.copy()
    df["income_binary"] = (df["income"] == ">50K").astype(int)
    df["sex_binary"] = (df["sex"] == "Male").astype(int)
    return df


@pytest.fixture
def biased_predictions():
    """y_true и y_pred с явной дискриминацией против Female."""
    rng = np.random.default_rng(0)
    n = 400
    sex = np.array(["Male"] * 200 + ["Female"] * 200)
    y_true = rng.integers(0, 2, size=n)
    # Female получают негативный класс чаще, независимо от истины
    y_pred = y_true.copy()
    female_mask = sex == "Female"
    flip = rng.random(size=female_mask.sum()) < 0.5
    y_pred[female_mask] = np.where(flip, 0, y_pred[female_mask])
    return {
        "y_true": y_true,
        "y_pred": y_pred,
        "sensitive": pd.DataFrame({"sex": sex, "race": ["White"] * n}),
    }

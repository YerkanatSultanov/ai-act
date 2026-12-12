"""Юнит-тесты функции transform() из ETL."""

import pytest

from src.etl.pipeline import transform


@pytest.mark.unit
def test_transform_creates_income_binary(sample_raw_df):
    out = transform(sample_raw_df)
    assert "income_binary" in out.columns
    assert set(out["income_binary"].unique()).issubset({0, 1})


@pytest.mark.unit
def test_transform_creates_sex_binary(sample_raw_df):
    out = transform(sample_raw_df)
    assert "sex_binary" in out.columns
    assert set(out["sex_binary"].unique()).issubset({0, 1})


@pytest.mark.unit
def test_transform_strips_strings(sample_raw_df):
    df = sample_raw_df.copy()
    df.loc[df.index[0], "workclass"] = "  Private  "
    out = transform(df)
    assert out.loc[out.index[0], "workclass"] == "Private"


@pytest.mark.unit
def test_transform_normalizes_income_dot(sample_raw_df):
    df = sample_raw_df.copy()
    df.loc[df.index[0], "income"] = ">50K."
    out = transform(df)
    assert out.loc[out.index[0], "income"] == ">50K"
    assert out.loc[out.index[0], "income_binary"] == 1


@pytest.mark.unit
def test_transform_preserves_row_count(sample_raw_df):
    out = transform(sample_raw_df)
    assert len(out) == len(sample_raw_df)

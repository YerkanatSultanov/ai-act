"""Юнит-тесты модуля очистки данных."""

import numpy as np
import pandas as pd
import pytest

from src.cleaning.cleaner import DataCleaner


@pytest.mark.unit
def test_initial_rows_recorded(sample_raw_df):
    cleaner = DataCleaner(sample_raw_df)
    assert cleaner.report["initial_rows"] == len(sample_raw_df)


@pytest.mark.unit
def test_remove_duplicates_removes_them(sample_raw_df):
    df = pd.concat([sample_raw_df, sample_raw_df.iloc[:5]])
    cleaner = DataCleaner(df)
    removed = cleaner.remove_duplicates()
    assert removed >= 5
    assert len(cleaner.df) == len(sample_raw_df)


@pytest.mark.unit
def test_handle_missing_drop_removes_nan_rows(sample_raw_df):
    df = sample_raw_df.copy()
    df.loc[df.index[:10], "age"] = np.nan
    cleaner = DataCleaner(df)
    handled = cleaner.handle_missing_values(strategy="drop")
    assert handled == 10
    assert cleaner.df["age"].isnull().sum() == 0


@pytest.mark.unit
def test_handle_missing_mode_fills_values(sample_raw_df):
    df = sample_raw_df.copy()
    df.loc[df.index[:5], "workclass"] = np.nan
    cleaner = DataCleaner(df)
    cleaner.handle_missing_values(strategy="mode")
    assert cleaner.df["workclass"].isnull().sum() == 0


@pytest.mark.unit
def test_validate_ranges_filters_invalid_age(sample_raw_df):
    df = sample_raw_df.copy()
    df.loc[df.index[0], "age"] = -5
    df.loc[df.index[1], "age"] = 200
    cleaner = DataCleaner(df)
    cleaner.validate_ranges()
    assert (cleaner.df["age"] >= 0).all()
    assert (cleaner.df["age"] <= 120).all()


@pytest.mark.unit
def test_validate_ranges_filters_invalid_hours(sample_raw_df):
    df = sample_raw_df.copy()
    df.loc[df.index[0], "hours_per_week"] = -10
    df.loc[df.index[1], "hours_per_week"] = 200
    cleaner = DataCleaner(df)
    cleaner.validate_ranges()
    assert (cleaner.df["hours_per_week"] >= 0).all()
    assert (cleaner.df["hours_per_week"] <= 168).all()


@pytest.mark.unit
def test_validate_categories_detects_invalid_sex(sample_raw_df):
    df = sample_raw_df.copy()
    df.loc[df.index[0], "sex"] = "Other"
    cleaner = DataCleaner(df)
    errors = cleaner.validate_categories()
    assert any("sex" in e for e in errors)


@pytest.mark.unit
def test_quality_report_has_expected_keys(sample_raw_df):
    cleaner = DataCleaner(sample_raw_df)
    cleaner.remove_duplicates()
    cleaner.validate_ranges()
    report = cleaner.generate_quality_report()
    for key in ("initial_rows", "final_rows", "rows_removed", "removal_pct"):
        assert key in report


@pytest.mark.unit
def test_get_clean_data_returns_dataframe(sample_raw_df):
    cleaner = DataCleaner(sample_raw_df)
    out = cleaner.get_clean_data()
    assert isinstance(out, pd.DataFrame)
    assert len(out) == len(sample_raw_df)

import sys
import os
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from sqlalchemy import create_engine

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))
from configs.config import DB_URL, TABLE_CLEAN, SENSITIVE_FEATURES, TARGET


class EDAAnalyzer:

    def __init__(self, df: pd.DataFrame):
        self.df = df

    def basic_statistics(self) -> dict:
        stats = {
            "shape": self.df.shape,
            "dtypes": dict(self.df.dtypes.value_counts()),
            "numeric_stats": self.df.describe().to_dict(),
            "categorical_stats": {}
        }
        for col in self.df.select_dtypes(include='object').columns:
            stats["categorical_stats"][col] = {
                "unique": self.df[col].nunique(),
                "top": self.df[col].mode()[0] if len(self.df[col].mode()) > 0 else None,
                "distribution": dict(self.df[col].value_counts().head(10))
            }
        return stats

    def plot_target_distribution(self) -> go.Figure:
        counts = self.df[TARGET].value_counts()
        fig = px.pie(
            values=counts.values,
            names=counts.index,
            title="Распределение дохода (Income)",
            color_discrete_sequence=['#2ecc71', '#e74c3c']
        )
        return fig

    def plot_sensitive_distribution(self) -> dict:
        figures = {}
        for feature in SENSITIVE_FEATURES:
            if feature in self.df.columns:
                fig = px.histogram(
                    self.df, x=feature, color=TARGET,
                    barmode='group',
                    title=f"Распределение '{feature}' по доходу",
                    color_discrete_sequence=['#3498db', '#e74c3c']
                )
                figures[feature] = fig
        return figures

    def plot_age_distribution(self) -> go.Figure:
        fig = px.histogram(
            self.df, x='age', color=TARGET,
            nbins=50,
            title="Распределение возраста по доходу",
            color_discrete_sequence=['#3498db', '#e74c3c'],
            opacity=0.7
        )
        return fig

    def plot_correlation_matrix(self) -> go.Figure:
        numeric_cols = self.df.select_dtypes(include=[np.number]).columns
        corr = self.df[numeric_cols].corr()

        fig = px.imshow(
            corr,
            title="Корреляционная матрица",
            color_continuous_scale='RdBu_r',
            aspect='auto',
            text_auto='.2f'
        )
        return fig

    def bias_in_data_analysis(self) -> dict:
        bias_report = {}

        for feature in SENSITIVE_FEATURES:
            if feature not in self.df.columns:
                continue

            groups = self.df.groupby(feature)['income_binary'].mean()
            total_positive_rate = self.df['income_binary'].mean()

            bias_report[feature] = {
                "positive_rate_by_group": dict(groups.round(4)),
                "overall_positive_rate": round(total_positive_rate, 4),
                "max_disparity": round(groups.max() - groups.min(), 4),
                "group_counts": dict(self.df[feature].value_counts()),
            }

            rates = groups.values
            if len(rates) >= 2 and max(rates) > 0:
                di = min(rates) / max(rates)
                bias_report[feature]["disparate_impact"] = round(di, 4)
                bias_report[feature]["is_biased"] = di < 0.8

        return bias_report

    def plot_bias_comparison(self) -> go.Figure:
        data = []
        for feature in SENSITIVE_FEATURES:
            if feature not in self.df.columns:
                continue
            groups = self.df.groupby(feature)['income_binary'].mean()
            for group_name, rate in groups.items():
                data.append({
                    "Атрибут": feature,
                    "Группа": str(group_name),
                    "Доля высокого дохода (>50K)": rate
                })

        df_plot = pd.DataFrame(data)
        fig = px.bar(
            df_plot,
            x="Группа",
            y="Доля высокого дохода (>50K)",
            color="Атрибут",
            barmode="group",
            title="Предвзятость в данных: доля высокого дохода по демографическим группам",
            color_discrete_sequence=['#9b59b6', '#e67e22']
        )
        fig.add_hline(y=0.5, line_dash="dash", line_color="gray",
                      annotation_text="50% порог")
        return fig

    def plot_hours_by_gender(self) -> go.Figure:
        fig = px.box(
            self.df, x='sex', y='hours_per_week', color=TARGET,
            title="Рабочие часы в неделю по полу и доходу",
            color_discrete_sequence=['#3498db', '#e74c3c']
        )
        return fig


def load_and_analyze():
    engine = create_engine(DB_URL)
    df = pd.read_sql_table(TABLE_CLEAN, engine)
    engine.dispose()

    analyzer = EDAAnalyzer(df)

    stats = analyzer.basic_statistics()
    bias = analyzer.bias_in_data_analysis()

    print("\n=== БАЗОВЫЕ СТАТИСТИКИ ===")
    print(f"Размер: {stats['shape']}")
    print(f"Типы: {stats['dtypes']}")

    print("\n=== BIAS В ДАННЫХ ===")
    for feature, info in bias.items():
        print(f"\n{feature}:")
        for k, v in info.items():
            print(f"  {k}: {v}")

    return analyzer


if __name__ == "__main__":
    load_and_analyze()

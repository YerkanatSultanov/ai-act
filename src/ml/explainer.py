import sys
import os
import numpy as np
import pandas as pd
import shap
import logging

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))

logging.basicConfig(level=logging.INFO, format='%(asctime)s [%(levelname)s] %(message)s')
logger = logging.getLogger(__name__)


class ModelExplainer:

    def __init__(self, model, X_train: pd.DataFrame, X_test: pd.DataFrame, feature_names: list = None):
        self.model = model
        self.X_train = X_train
        self.X_test = X_test
        self.feature_names = feature_names or X_train.columns.tolist()
        self.explainer = None
        self.shap_values = None

    def compute_shap_values(self, sample_size: int = 500):
        logger.info(f"Вычисление SHAP values (sample={sample_size})...")

        if len(self.X_test) > sample_size:
            X_sample = self.X_test.sample(sample_size, random_state=42)
        else:
            X_sample = self.X_test

        self.explainer = shap.TreeExplainer(self.model)
        self.shap_values = self.explainer.shap_values(X_sample)

        logger.info(f"SHAP values вычислены: shape={np.array(self.shap_values).shape}")
        return self.shap_values, X_sample

    def get_feature_importance(self) -> pd.DataFrame:
        if self.shap_values is None:
            raise ValueError("Сначала вызовите compute_shap_values()")

        sv = np.array(self.shap_values)
        if isinstance(self.shap_values, list):
            # shap < 0.44: list of [class0, class1] each (n, features)
            vals = np.abs(self.shap_values[1]).mean(axis=0)
        elif sv.ndim == 3:
            # shap >= 0.44: 3D array (n_samples, n_features, n_classes)
            vals = np.abs(sv[:, :, 1]).mean(axis=0)
        else:
            # regression / binary flat (n, features)
            vals = np.abs(sv).mean(axis=0)

        importance = pd.DataFrame({
            "feature": self.feature_names,
            "mean_shap_value": vals
        }).sort_values("mean_shap_value", ascending=False)

        return importance

    def get_sensitive_feature_impact(self, sensitive_features: list) -> dict:
        importance = self.get_feature_importance()

        total_importance = importance["mean_shap_value"].sum()
        sensitive_impact = {}

        for feature in sensitive_features:
            matches = importance[importance["feature"].str.contains(feature, case=False)]
            if len(matches) > 0:
                impact = matches["mean_shap_value"].sum()
                sensitive_impact[feature] = {
                    "shap_importance": round(impact, 6),
                    "percentage_of_total": round(impact / total_importance * 100, 2),
                    "rank": int(importance[importance["feature"].str.contains(feature, case=False)].index[0]) + 1
                }

        return sensitive_impact

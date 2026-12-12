import sys
import os
import pandas as pd
import numpy as np
import logging
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from fairlearn.metrics import (
    MetricFrame,
    demographic_parity_difference,
    demographic_parity_ratio,
    equalized_odds_difference
)
from fairlearn.postprocessing import ThresholdOptimizer

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))
from configs.config import SENSITIVE_FEATURES

logging.basicConfig(level=logging.INFO, format='%(asctime)s [%(levelname)s] %(message)s')
logger = logging.getLogger(__name__)


class BiasDetector:

    def __init__(self, y_true, y_pred, sensitive_features: pd.DataFrame):
        self.y_true = np.array(y_true)
        self.y_pred = np.array(y_pred)
        self.sensitive_features = sensitive_features.reset_index(drop=True)

    def compute_disparate_impact(self, feature: str) -> dict:
        groups = self.sensitive_features[feature]
        results = {}

        group_rates = {}
        for group in groups.unique():
            mask = groups == group
            if mask.sum() > 0:
                rate = self.y_pred[mask].mean()
                group_rates[group] = round(rate, 4)

        if len(group_rates) >= 2:
            max_rate = max(group_rates.values())
            min_rate = min(group_rates.values())
            di = round(min_rate / max_rate, 4) if max_rate > 0 else 0

            results = {
                "group_positive_rates": group_rates,
                "disparate_impact": di,
                "is_fair": di >= 0.8,
                "threshold": 0.8,
                "interpretation": "СПРАВЕДЛИВО" if di >= 0.8 else "ДИСКРИМИНАЦИЯ ОБНАРУЖЕНА"
            }

        return results

    def compute_fairness_metrics(self, feature: str) -> dict:
        sf = self.sensitive_features[feature]

        metric_frame = MetricFrame(
            metrics={
                "accuracy": accuracy_score,
                "selection_rate": lambda y_t, y_p: y_p.mean(),
            },
            y_true=self.y_true,
            y_pred=self.y_pred,
            sensitive_features=sf
        )

        dpd = demographic_parity_difference(
            self.y_true, self.y_pred, sensitive_features=sf
        )
        dpr = demographic_parity_ratio(
            self.y_true, self.y_pred, sensitive_features=sf
        )

        eod = equalized_odds_difference(
            self.y_true, self.y_pred, sensitive_features=sf
        )

        return {
            "accuracy_by_group": metric_frame.by_group["accuracy"].to_dict(),
            "selection_rate_by_group": metric_frame.by_group["selection_rate"].to_dict(),
            "demographic_parity_difference": round(dpd, 4),
            "demographic_parity_ratio": round(dpr, 4),
            "equalized_odds_difference": round(eod, 4),
            "is_dp_fair": abs(dpd) < 0.1,
            "is_eo_fair": abs(eod) < 0.1,
        }

    def full_bias_report(self) -> dict:
        report = {}
        for feature in SENSITIVE_FEATURES:
            if feature in self.sensitive_features.columns:
                logger.info(f"\n--- Анализ предвзятости по '{feature}' ---")
                di = self.compute_disparate_impact(feature)
                fairness = self.compute_fairness_metrics(feature)

                report[feature] = {**di, **fairness}

                logger.info(f"  Disparate Impact: {di.get('disparate_impact', 'N/A')}")
                logger.info(f"  Интерпретация: {di.get('interpretation', 'N/A')}")
                logger.info(f"  Demographic Parity Diff: {fairness['demographic_parity_difference']}")
                logger.info(f"  Equalized Odds Diff: {fairness['equalized_odds_difference']}")

        return report


class BiasMitigator:

    def __init__(self, estimator, X_train, y_train, sensitive_train):
        self.estimator = estimator
        self.X_train = X_train
        self.y_train = y_train
        self.sensitive_train = sensitive_train
        self.mitigated_model = None

    def apply_threshold_optimizer(self, feature: str, constraint: str = "equalized_odds"):
        logger.info(f"Применение ThresholdOptimizer (constraint={constraint}, feature={feature})")

        self.mitigated_model = ThresholdOptimizer(
            estimator=self.estimator,
            constraints=constraint,
            predict_method='predict_proba',
            prefit=True
        )

        sf = self.sensitive_train[feature]
        self.mitigated_model.fit(self.X_train, self.y_train, sensitive_features=sf)

        logger.info("ThresholdOptimizer обучен")
        return self.mitigated_model

    def predict_mitigated(self, X_test, sensitive_test, feature: str) -> np.ndarray:
        sf = sensitive_test[feature]
        return self.mitigated_model.predict(X_test, sensitive_features=sf)

    def compare_before_after(self, y_true, y_pred_before, y_pred_after,
                              sensitive_test, feature: str) -> dict:
        sf = sensitive_test[feature]

        comparison = {
            "before": {
                "accuracy": round(accuracy_score(y_true, y_pred_before), 4),
                "f1": round(f1_score(y_true, y_pred_before), 4),
                "demographic_parity_diff": round(
                    demographic_parity_difference(y_true, y_pred_before, sensitive_features=sf), 4
                ),
                "equalized_odds_diff": round(
                    equalized_odds_difference(y_true, y_pred_before, sensitive_features=sf), 4
                ),
                "disparate_impact": round(
                    demographic_parity_ratio(y_true, y_pred_before, sensitive_features=sf), 4
                ),
            },
            "after": {
                "accuracy": round(accuracy_score(y_true, y_pred_after), 4),
                "f1": round(f1_score(y_true, y_pred_after), 4),
                "demographic_parity_diff": round(
                    demographic_parity_difference(y_true, y_pred_after, sensitive_features=sf), 4
                ),
                "equalized_odds_diff": round(
                    equalized_odds_difference(y_true, y_pred_after, sensitive_features=sf), 4
                ),
                "disparate_impact": round(
                    demographic_parity_ratio(y_true, y_pred_after, sensitive_features=sf), 4
                ),
            }
        }

        comparison["improvement"] = {
            "accuracy_change": round(
                comparison["after"]["accuracy"] - comparison["before"]["accuracy"], 4
            ),
            "fairness_improvement_dp": round(
                abs(comparison["before"]["demographic_parity_diff"]) -
                abs(comparison["after"]["demographic_parity_diff"]), 4
            ),
            "fairness_improvement_eo": round(
                abs(comparison["before"]["equalized_odds_diff"]) -
                abs(comparison["after"]["equalized_odds_diff"]), 4
            ),
        }

        logger.info("\n=== СРАВНЕНИЕ ДО / ПОСЛЕ DEBIASING ===")
        logger.info(f"  Accuracy: {comparison['before']['accuracy']} → {comparison['after']['accuracy']}")
        logger.info(f"  F1: {comparison['before']['f1']} → {comparison['after']['f1']}")
        logger.info(f"  DP Diff: {comparison['before']['demographic_parity_diff']} → {comparison['after']['demographic_parity_diff']}")
        logger.info(f"  EO Diff: {comparison['before']['equalized_odds_diff']} → {comparison['after']['equalized_odds_diff']}")
        logger.info(f"  DI: {comparison['before']['disparate_impact']} → {comparison['after']['disparate_impact']}")

        return comparison

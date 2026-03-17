"""XGBoost 가격 회귀 및 방향 분류 모델."""

import os
import sys
import joblib
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))
from config.settings import XGB_PARAMS, XGB_EARLY_STOPPING, RANDOM_SEED

from xgboost import XGBRegressor, XGBClassifier


# ===================================================================== #
# Price regression
# ===================================================================== #
class XGBoostPriceModel:
    """XGBRegressor wrapper for stock price prediction."""

    def __init__(self, **override_params):
        params = {
            **XGB_PARAMS,
            'early_stopping_rounds': XGB_EARLY_STOPPING,
            **override_params,
        }
        self.model = XGBRegressor(**params)

    # ------------------------------------------------------------------ #
    def train(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: np.ndarray,
        y_val: np.ndarray,
    ):
        """Fit with early stopping on the validation set."""
        self.model.fit(
            X_train, y_train,
            eval_set=[(X_val, y_val)],
            verbose=50,
        )

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Return price predictions as 1-D array."""
        return self.model.predict(X)

    def feature_importance(self) -> dict:
        """Return feature importances sorted descending."""
        imp = self.model.get_booster().get_score(importance_type='gain')
        return dict(sorted(imp.items(), key=lambda kv: kv[1], reverse=True))

    def save(self, path: str) -> None:
        joblib.dump(self.model, path)

    def load(self, path: str) -> None:
        self.model = joblib.load(path)


# ===================================================================== #
# Direction classification
# ===================================================================== #
class XGBoostDirectionModel:
    """XGBClassifier wrapper for up/down direction prediction."""

    def __init__(self, **override_params):
        params = {
            **XGB_PARAMS,
            'objective': 'binary:logistic',
            'eval_metric': 'logloss',
            'early_stopping_rounds': XGB_EARLY_STOPPING,
            **override_params,
        }
        params.setdefault('random_state', RANDOM_SEED)
        self.model = XGBClassifier(**params)

    # ------------------------------------------------------------------ #
    def train(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: np.ndarray,
        y_val: np.ndarray,
    ):
        """Fit with early stopping on the validation set."""
        self.model.fit(
            X_train, y_train,
            eval_set=[(X_val, y_val)],
            verbose=50,
        )

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Return predicted probabilities for the positive class (up)."""
        return self.model.predict_proba(X)[:, 1]

    def feature_importance(self) -> dict:
        """Return feature importances sorted descending."""
        imp = self.model.get_booster().get_score(importance_type='gain')
        return dict(sorted(imp.items(), key=lambda kv: kv[1], reverse=True))

    def save(self, path: str) -> None:
        joblib.dump(self.model, path)

    def load(self, path: str) -> None:
        self.model = joblib.load(path)

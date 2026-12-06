"""
Supervised learning models for student retention and lead scoring.
Includes XGBoost, LightGBM, and ensemble approaches with proper validation.
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.metrics import (
    roc_auc_score, precision_recall_curve, average_precision_score,
    classification_report, confusion_matrix, roc_curve
)
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from imblearn.over_sampling import SMOTE
import joblib
from typing import Dict, Tuple, List


def _smote(X: pd.DataFrame, y: pd.Series, random_state: int):
    """Oversample the minority class. Call this on TRAINING data only, after the split."""
    X_res, y_res = SMOTE(random_state=random_state).fit_resample(X, y)
    return pd.DataFrame(X_res, columns=X.columns), pd.Series(y_res)


def _split_then_prepare(X: pd.DataFrame, y: pd.Series, test_size: float, random_state: int):
    """Split FIRST (stratified, natural class balance kept in test), then impute from train medians.

    Returns X_train, X_test, y_train, y_test. Resampling is applied later, to train only.
    """
    X = X.replace([np.inf, -np.inf], np.nan)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    medians = X_train.median()
    return X_train.fillna(medians), X_test.fillna(medians), y_train, y_test


def _cv_scores(fit_predict, X_train: pd.DataFrame, y_train: pd.Series, use_smote: bool, random_state: int):
    """Stratified 5-fold ROC AUC on the training portion; SMOTE is fit inside each fold only."""
    scores = []
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=random_state)
    for tr_idx, va_idx in skf.split(X_train, y_train):
        X_tr, y_tr = X_train.iloc[tr_idx], y_train.iloc[tr_idx]
        X_va, y_va = X_train.iloc[va_idx], y_train.iloc[va_idx]
        if use_smote:
            X_tr, y_tr = _smote(X_tr, y_tr, random_state)
        scores.append(roc_auc_score(y_va, fit_predict(X_tr, y_tr, X_va)))
    return np.array(scores)


class RetentionModel:
    """Student retention prediction model with early and mid-semester variants."""
    
    def __init__(self, feature_set: str = 'mid', random_state: int = 42):
        self.feature_set = feature_set
        self.random_state = random_state
        self.model = None
        self.feature_names = []
        self.scaler = None
        self.shap_explainer = None
        
    def train(
        self, X: pd.DataFrame, y: pd.Series, use_smote: bool = True, params: dict = None
    ) -> Dict:
        """Train retention model with cross-validation.
        Args:
            params: Optional tuned hyperparameters (from src.tuning.tune_retention_model).
                    If None, uses sensible defaults.
        """
        # Split first, then rebalance only the training data (no synthetic rows near the test set).
        X_train, X_test, y_train, y_test = _split_then_prepare(X, y, 0.2, self.random_state)
        X_fit, y_fit = _smote(X_train, y_train, self.random_state) if use_smote else (X_train, y_train)

        # Use tuned params or defaults
        default_params = dict(
            n_estimators=200, max_depth=6, learning_rate=0.05,
            subsample=0.8, colsample_bytree=0.8, random_state=self.random_state, eval_metric='auc'
        )
        model_params = {**default_params, **(params or {})}
        self.model = XGBClassifier(**model_params)

        self.model.fit(X_fit, y_fit, verbose=False)

        self.feature_names = list(X.columns)

        # Cross-validation on the training portion; SMOTE inside each fold
        def _fit_predict(X_tr, y_tr, X_va):
            m = XGBClassifier(**model_params)
            m.fit(X_tr, y_tr, verbose=False)
            return m.predict_proba(X_va)[:, 1]

        cv_scores = _cv_scores(_fit_predict, X_train, y_train, use_smote, self.random_state)

        # Predictions
        y_pred_proba = self.model.predict_proba(X_test)[:, 1]
        y_pred = self.model.predict(X_test)
        
        # Metrics
        auc = roc_auc_score(y_test, y_pred_proba)
        ap = average_precision_score(y_test, y_pred_proba)
        
        # SHAP explainer (lazy import to avoid numba/numpy version constraints at import time)
        import shap
        self.shap_explainer = shap.TreeExplainer(self.model)
        
        self.test_auc = auc
        self.test_ap = ap
        results = {
            'cv_auc_mean': cv_scores.mean(),
            'cv_auc_std': cv_scores.std(),
            'test_auc': auc,
            'test_ap': ap,
            'classification_report': classification_report(y_test, y_pred, output_dict=True),
            'confusion_matrix': confusion_matrix(y_test, y_pred).tolist(),
            'feature_importance': dict(zip(self.feature_names, self.model.feature_importances_)),
            'y_test': y_test.values,
            'y_pred_proba': y_pred_proba
        }
        
        return results
    
    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Make predictions."""
        if self.model is None:
            raise ValueError("Model not trained. Call train() first.")
        X = X[self.feature_names].fillna(X[self.feature_names].median())
        return self.model.predict_proba(X)[:, 1]
    
    def get_shap_values(self, X: pd.DataFrame, max_samples: int = 100) -> Tuple:
        """Get SHAP values for model interpretation."""
        if self.model is None:
            raise ValueError("Model not trained. Call train() first.")
        if self.shap_explainer is None:
            import shap
            self.shap_explainer = shap.TreeExplainer(self.model)
        
        X_sample = X.sample(min(max_samples, len(X)), random_state=self.random_state)
        shap_values = self.shap_explainer.shap_values(X_sample)
        return shap_values, X_sample
    
    def save(self, filepath: str):
        """Save model to disk."""
        joblib.dump({
            'model': self.model,
            'feature_names': self.feature_names,
            'feature_set': self.feature_set,
            'test_auc': getattr(self, 'test_auc', None),
            'test_ap': getattr(self, 'test_ap', None),
        }, filepath)
    
    @classmethod
    def load(cls, filepath: str):
        """Load model from disk."""
        data = joblib.load(filepath)
        instance = cls(feature_set=data['feature_set'])
        instance.model = data['model']
        instance.feature_names = data['feature_names']
        return instance


class LeadScoringModel:
    """Lead scoring model for enrollment prediction (XGBoost + LightGBM ensemble)."""
    
    def __init__(self, random_state: int = 42):
        self.random_state = random_state
        self.model = None  # Primary (XGB) for SHAP
        self.lgb_model = None  # Second ensemble component
        self.ensemble_weights = (0.6, 0.4)
        self.feature_names = []
        self.shap_explainer = None
        
    def train(
        self, X: pd.DataFrame, y: pd.Series, use_smote: bool = True, params: dict = None
    ) -> Dict:
        """Train lead scoring model with cross-validation.
        Args:
            params: Optional from src.tuning.tune_lead_scoring_model: dict with
                    best_xgb_params, best_lgb_params, ensemble_weight.
                    If None, uses sensible defaults.
        """
        # Split first, then rebalance only the training data. The test set keeps the natural
        # enrollment rate, so AUC / AP / precision / recall describe the real population.
        X_train, X_test, y_train, y_test = _split_then_prepare(X, y, 0.2, self.random_state)
        X_fit, y_fit = _smote(X_train, y_train, self.random_state) if use_smote else (X_train, y_train)

        # Use tuned params or defaults
        if params:
            xgb_params = dict(params.get("best_xgb_params", {}))
            lgb_params = dict(params.get("best_lgb_params", {}))
            self.ensemble_weights = (
                params.get("ensemble_weight", 0.6),
                1 - params.get("ensemble_weight", 0.6),
            )
        else:
            xgb_params = dict(
                n_estimators=200, max_depth=5, learning_rate=0.05,
                subsample=0.8, colsample_bytree=0.8, random_state=self.random_state,
                eval_metric='auc'
            )
            lgb_params = dict(
                n_estimators=200, max_depth=5, learning_rate=0.05,
                subsample=0.8, colsample_bytree=0.8, random_state=self.random_state, verbose=-1
            )
            self.ensemble_weights = (0.6, 0.4)

        # No early stopping against the test set: that would tune the model on the data we report on.
        xgb_params.pop("early_stopping_rounds", None)
        xgb_model = XGBClassifier(**xgb_params)
        lgb_model = LGBMClassifier(**lgb_params)

        xgb_model.fit(X_fit, y_fit, verbose=False)
        lgb_model.fit(X_fit, y_fit)

        # Ensemble predictions (weighted average)
        w_xgb, w_lgb = self.ensemble_weights
        xgb_proba = xgb_model.predict_proba(X_test)[:, 1]
        lgb_proba = lgb_model.predict_proba(X_test)[:, 1]
        y_pred_proba = w_xgb * xgb_proba + w_lgb * lgb_proba
        y_pred = (y_pred_proba > 0.5).astype(int)

        self.model = xgb_model
        self.lgb_model = lgb_model
        self.feature_names = list(X.columns)

        # Cross-validation on the training portion; SMOTE inside each fold
        def _fit_predict(X_tr, y_tr, X_va):
            xgb_cv = XGBClassifier(**xgb_params)
            lgb_cv = LGBMClassifier(**lgb_params)
            xgb_cv.fit(X_tr, y_tr, verbose=False)
            lgb_cv.fit(X_tr, y_tr)
            return w_xgb * xgb_cv.predict_proba(X_va)[:, 1] + w_lgb * lgb_cv.predict_proba(X_va)[:, 1]

        cv_scores = _cv_scores(_fit_predict, X_train, y_train, use_smote, self.random_state)

        # Metrics
        auc = roc_auc_score(y_test, y_pred_proba)
        ap = average_precision_score(y_test, y_pred_proba)
        self.test_auc = auc
        self.test_ap = ap

        # SHAP explainer (lazy import to avoid numba/numpy version constraints at import time)
        import shap
        self.shap_explainer = shap.TreeExplainer(self.model)
        
        # Feature importance (combined)
        feature_importance = {}
        for feat in self.feature_names:
            xgb_imp = xgb_model.feature_importances_[self.feature_names.index(feat)]
            lgb_imp = lgb_model.feature_importances_[self.feature_names.index(feat)]
            feature_importance[feat] = w_xgb * xgb_imp + w_lgb * lgb_imp
        self._feature_importance = feature_importance
        
        results = {
            'cv_auc_mean': float(np.mean(cv_scores)),
            'cv_auc_std': float(np.std(cv_scores)),
            'test_auc': auc,
            'test_ap': ap,
            'classification_report': classification_report(y_test, y_pred, output_dict=True),
            'confusion_matrix': confusion_matrix(y_test, y_pred).tolist(),
            'feature_importance': feature_importance,
            'y_test': y_test.values,
            'y_pred_proba': y_pred_proba
        }
        
        return results
    
    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Make predictions (ensemble if lgb_model exists)."""
        if self.model is None:
            raise ValueError("Model not trained. Call train() first.")
        X = X[self.feature_names].fillna(X[self.feature_names].median())
        xgb_p = self.model.predict_proba(X)[:, 1]
        if self.lgb_model is not None:
            lgb_p = self.lgb_model.predict_proba(X)[:, 1]
            w_xgb, w_lgb = self.ensemble_weights
            return w_xgb * xgb_p + w_lgb * lgb_p
        return xgb_p
    
    def get_shap_values(self, X: pd.DataFrame, max_samples: int = 100) -> Tuple:
        """Get SHAP values for model interpretation."""
        if self.model is None:
            raise ValueError("Model not trained. Call train() first.")
        if self.shap_explainer is None:
            import shap
            self.shap_explainer = shap.TreeExplainer(self.model)
        
        X_sample = X.sample(min(max_samples, len(X)), random_state=self.random_state)
        shap_values = self.shap_explainer.shap_values(X_sample)
        return shap_values, X_sample
    
    def save(self, filepath: str):
        """Save model to disk (includes test metrics for API)."""
        joblib.dump({
            'model': self.model,
            'lgb_model': self.lgb_model,
            'feature_names': self.feature_names,
            'ensemble_weights': self.ensemble_weights,
            'test_auc': getattr(self, 'test_auc', None),
            'test_ap': getattr(self, 'test_ap', None),
            'feature_importance': getattr(self, '_feature_importance', None),
        }, filepath)
    
    @classmethod
    def load(cls, filepath: str):
        """Load model from disk."""
        data = joblib.load(filepath)
        instance = cls()
        instance.model = data['model']
        instance.lgb_model = data.get('lgb_model')
        instance.feature_names = data['feature_names']
        instance.ensemble_weights = data.get('ensemble_weights', (0.6, 0.4))
        return instance

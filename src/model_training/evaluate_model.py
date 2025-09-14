"""
Enhanced Model Evaluation Module with Uncertainty Quantification and Drift Detection Hooks
"""

import numpy as np
import pandas as pd
from sklearn.metrics import (
    roc_auc_score, accuracy_score, precision_score, recall_score, f1_score,
    classification_report, confusion_matrix, roc_curve, precision_recall_curve,
    average_precision_score
)
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, Any, List, Optional
import logging
from datetime import datetime
import warnings
from sklearn.calibration import calibration_curve
from scipy import stats

warnings.filterwarnings('ignore')
logger = logging.getLogger(__name__)

class ModelEvaluator:
    """Comprehensive Model Evaluation with Drift & Calibration Monitoring"""

    def __init__(self):
        self.evaluation_results = {}
        # Store drift detection stats and calibration info
        self.drift_scores = []
        self.calibration_metrics = []

    def calculate_comprehensive_metrics(self, y_true: np.ndarray, y_prob: np.ndarray,
                                        thresholds: Optional[List[float]] = None) -> Dict[str, Any]:
        if thresholds is None:
            thresholds = [0.3, 0.4, 0.5, 0.6, 0.7]
        metrics_by_threshold = {}

        for t in thresholds:
            y_pred = (y_prob >= t).astype(int)
            metrics_by_threshold[t] = {
                'accuracy': accuracy_score(y_true, y_pred),
                'precision': precision_score(y_true, y_pred, zero_division=0),
                'recall': recall_score(y_true, y_pred, zero_division=0),
                'f1_score': f1_score(y_true, y_pred, zero_division=0),
                'specificity': self._calculate_specificity(y_true, y_pred),
                'support_positive': int(np.sum(y_pred == 1)),
                'support_negative': int(np.sum(y_pred == 0)),
            }

        overall_metrics = {
            'auc_roc': roc_auc_score(y_true, y_prob),
            'auc_pr': average_precision_score(y_true, y_prob),
            'log_loss': self._calculate_log_loss(y_true, y_prob),
            'brier_score': self._calculate_brier_score(y_true, y_prob),
            'ks_statistic': self._calculate_ks_statistic(y_true, y_prob),
            'calibration_error': self._calibration_error(y_true, y_prob),
        }

        optimal_thresh = self._find_optimal_threshold(y_true, y_prob)

        # Store calibration and drift info for monitoring
        self.calibration_metrics.append({
            'timestamp': datetime.utcnow().isoformat(),
            'calibration_error': overall_metrics['calibration_error']
        })

        # (Drift detection metrics to be updated externally via hooks)

        return {
            'metrics_by_threshold': metrics_by_threshold,
            'overall_metrics': overall_metrics,
            'optimal_threshold': optimal_thresh,
            'evaluation_timestamp': datetime.utcnow().isoformat()
        }

    def _calculate_specificity(self, y_true, y_pred):
        tn = np.sum((y_true == 0) & (y_pred == 0))
        fp = np.sum((y_true == 0) & (y_pred == 1))
        return tn / (tn + fp) if (tn + fp) > 0 else 0.0

    def _calculate_log_loss(self, y_true, y_prob):
        eps = 1e-15
        y_prob = np.clip(y_prob, eps, 1 - eps)
        return -np.mean(y_true * np.log(y_prob) + (1 - y_true) * np.log(1 - y_prob))

    def _calculate_brier_score(self, y_true, y_prob):
        return np.mean((y_prob - y_true) ** 2)

    def _calculate_ks_statistic(self, y_true, y_prob):
        positive_scores = y_prob[y_true == 1]
        negative_scores = y_prob[y_true == 0]
        return stats.ks_2samp(positive_scores, negative_scores)[0]

    def _calibration_error(self, y_true, y_prob, n_bins: int = 10):
        """Estimate calibration error (ECE) via binning."""
        prob_true, prob_pred = calibration_curve(y_true, y_prob, n_bins=n_bins)
        ece = np.sum(np.abs(prob_true - prob_pred) * np.histogram(y_prob, bins=n_bins)[0] / len(y_prob))
        return ece

    def _find_optimal_threshold(self, y_true, y_prob):
        fpr, tpr, thresholds = roc_curve(y_true, y_prob)
        youden_j = tpr - fpr
        idx = np.argmax(youden_j)
        precision, recall, pr_thresholds = precision_recall_curve(y_true, y_prob)
        f1_scores = 2 * precision * recall / (precision + recall + 1e-8)
        f1_idx = np.argmax(f1_scores)
        return {
            'youden_threshold': thresholds[idx],
            'youden_score': youden_j[idx],
            'f1_threshold': pr_thresholds[f1_idx] if f1_idx < len(pr_thresholds) else 0.5,
            'f1_score': f1_scores[f1_idx],
        }

    def create_evaluation_plots(self, y_true: np.ndarray, y_prob: np.ndarray,
                                save_path: Optional[str] = None) -> Dict[str, plt.Figure]:
        figures = {}

        # ROC Curve
        fig, ax = plt.subplots(figsize=(8, 6))
        fpr, tpr, _ = roc_curve(y_true, y_prob)
        auc = roc_auc_score(y_true, y_prob)
        ax.plot(fpr, tpr, label=f'ROC Curve (AUC = {auc:.3f})')
        ax.plot([0, 1], [0, 1], 'k--', label='Random Classifier')
        ax.set_xlabel('False Positive Rate')
        ax.set_ylabel('True Positive Rate')
        ax.set_title('ROC Curve')
        ax.legend()
        ax.grid(True, alpha=0.3)
        figures['roc_curve'] = fig

        # Precision-Recall Curve
        fig2, ax2 = plt.subplots(figsize=(8, 6))
        precision, recall, _ = precision_recall_curve(y_true, y_prob)
        avg_prec = average_precision_score(y_true, y_prob)
        ax2.plot(recall, precision, label=f'PR Curve (AP = {avg_prec:.3f})')
        ax2.axhline(np.mean(y_true), linestyle='--', label='Baseline')
        ax2.set_xlabel('Recall')
        ax2.set_ylabel('Precision')
        ax2.set_title('Precision-Recall Curve')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        figures['pr_curve'] = fig2

        # Prediction Distribution and Calibration Plots
        fig3, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))
        ax1.hist(y_prob[y_true == 0], bins=50, alpha=0.7, density=True, label='Negative')
        ax1.hist(y_prob[y_true == 1], bins=50, alpha=0.7, density=True, label='Positive')
        ax1.set_xlabel('Predicted Probability')
        ax1.set_ylabel('Density')
        ax1.set_title('Prediction Distributions')
        ax1.legend()
        ax1.grid(True, alpha=0.3)

        prob_true, prob_pred = calibration_curve(y_true, y_prob, n_bins=10)
        ax2.plot(prob_pred, prob_true, marker='o', label='Model')
        ax2.plot([0,1],[0,1], linestyle='--', label='Perfect Calibration')
        ax2.set_xlabel('Mean Predicted Probability')
        ax2.set_ylabel('Fraction of Positives')
        ax2.set_title('Calibration Plot')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        figures['distribution_calibration'] = fig3

        # Confusion Matrix at optimal threshold
        optimal = self._find_optimal_threshold(y_true, y_prob)['youden_threshold']
        y_pred = (y_prob >= optimal).astype(int)
        fig4, ax4 = plt.subplots(figsize=(8, 6))
        cm = confusion_matrix(y_true, y_pred)
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax4)
        ax4.set_xlabel('Predicted')
        ax4.set_ylabel('Actual')
        ax4.set_title(f'Confusion Matrix @ Threshold={optimal:.3f}')
        figures['confusion_matrix'] = fig4

        if save_path:
            for name, fig in figures.items():
                fig.savefig(f"{save_path}_{name}.png", dpi=300, bbox_inches='tight')

        return figures

    def analyze_feature_importance(self, model: Any, feature_names: Optional[List[str]] = None,
                                   top_n: int = 20, save_path: Optional[str] = None) -> Dict[str, Any]:
        importance_data = {}

        try:
            if hasattr(model, 'feature_importances_'):
                importances = model.feature_importances_
                importance_type = 'gain'
            elif hasattr(model, 'get_score'):
                score_dict = model.get_score(importance_type='gain')
                importances = [score_dict.get(f'f{i}', 0) for i in range(len(feature_names or []))]
                importance_type = 'gain'
            elif hasattr(model, 'feature_importance'):
                importances = model.feature_importance(importance_type='gain')
                importance_type = 'gain'
            else:
                logger.warning("Model does not support feature importance")
                return {}

            if feature_names is None:
                feature_names = [f'feature_{i}' for i in range(len(importances))]

            df_imp = pd.DataFrame({
                'feature': feature_names[:len(importances)],
                'importance': importances
            }).sort_values('importance', ascending=False)

            importance_data = {
                'importance_scores': df_imp.to_dict(orient='records'),
                'importance_type': importance_type
            }

            fig, ax = plt.subplots(figsize=(10, max(6, top_n * 0.3)))
            sns.barplot(data=df_imp.head(top_n), x='importance', y='feature', ax=ax)
            ax.set_title(f'Top {top_n} Feature Importances ({importance_type})')
            ax.set_xlabel('Importance')
            if save_path:
                fig.savefig(f'{save_path}_feature_importance.png', dpi=300, bbox_inches='tight')
            importance_data['plot'] = fig

            return importance_data
        except Exception as e:
            logger.error(f'Error in feature importance analysis: {e}')
            return {}

    def generate_model_report(self, model_name: str, y_true: np.ndarray, y_prob: np.ndarray,
                              model: Optional[Any] = None, feature_names: Optional[List[str]] = None) -> Dict[str, Any]:
        logger.info(f"Generating evaluation report for {model_name}")

        report = {
            'model_name': model_name,
            'evaluation_timestamp': datetime.utcnow().isoformat(),
            'data_summary': {
                'total_samples': int(len(y_true)),
                'positive_samples': int(np.sum(y_true)),
                'negative_samples': int(len(y_true) - np.sum(y_true)),
                'positive_rate': float(np.mean(y_true))
            }
        }

        report['metrics'] = self.calculate_comprehensive_metrics(y_true, y_prob)

        if model is not None:
            report['feature_importance'] = self.analyze_feature_importance(model, feature_names)

        thresh = report['metrics']['optimal_threshold']['youden_threshold']
        y_pred = (y_prob >= thresh).astype(int)
        report['classification_report'] = classification_report(y_true, y_pred, output_dict=True)

        self.evaluation_results[model_name] = report
        logger.info(f"Evaluation completed. AUC: {report['metrics']['overall_metrics']['auc_roc']:.4f}")

        return report

    def compare_models(self, model_metrics: Dict[str, Dict]) -> pd.DataFrame:
        rows = []
        for name, metrics in model_metrics.items():
            overall = metrics.get('metrics', {}).get('overall_metrics', {})
            thresh_metrics = metrics.get('metrics', {}).get('metrics_by_threshold', {})
            base_thresh = 0.5
            if base_thresh in thresh_metrics:
                tm = thresh_metrics[base_thresh]
            else:
                tm = next(iter(thresh_metrics.values())) if thresh_metrics else {}
            rows.append({
                'Model': name,
                'AUC-ROC': overall.get('auc_roc', np.nan),
                'AUC-PR': overall.get('auc_pr', np.nan),
                'Accuracy': tm.get('accuracy', np.nan),
                'Precision': tm.get('precision', np.nan),
                'Recall': tm.get('recall', np.nan),
                'F1-Score': tm.get('f1_score', np.nan),
                'Log Loss': overall.get('log_loss', np.nan),
                'Brier Score': overall.get('brier_score', np.nan)
            })
        df = pd.DataFrame(rows)
        return df.sort_values('AUC-ROC', ascending=False)

# Example usage:
# evaluator = ModelEvaluator()
# report = evaluator.generate_model_report('xgb_model', y_true, y_pred_prob, model, feature_names)


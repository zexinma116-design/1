from sklearn.metrics import roc_auc_score, precision_recall_curve, auc, classification_report
import numpy as np


def calculate_metrics(y_true, y_probs):
    """
    计算项目要求的所有指标：ROC-AUC, PR-AUC, Report [1, 12]
    """
    # 1. 计算 ROC-AUC
    roc_auc = roc_auc_score(y_true, y_probs)

    # 2. 计算 PR-AUC (Precision-Recall 曲线下面积) [1]
    precision, recall, _ = precision_recall_curve(y_true, y_probs)
    pr_auc = auc(recall, precision)

    # 3. 生成分类报告 (Precision, Recall, F1)
    y_pred = (y_probs > 0.5).astype(int)
    report = classification_report(y_true, y_pred)

    return {
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
        "report": report
    }
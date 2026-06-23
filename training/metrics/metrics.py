from sklearn.metrics import roc_auc_score, precision_recall_curve, auc, classification_report
import numpy as np


def calculate_metrics(y_true, y_probs):
    """
    计算项目要求的所有核心指标
    :param y_true: 真实标签
    :param y_probs: 模型输出的流失概率
    """
    # 计算 ROC-AUC
    roc_auc = roc_auc_score(y_true, y_probs)

    # 计算 PR 曲线下的面积
    precision, recall, _ = precision_recall_curve(y_true, y_probs)
    pr_auc = auc(recall, precision)

    # 生成详细的分类报告 (Precision, Recall, F1)
    y_pred = (y_probs > 0.5).astype(int)
    report = classification_report(y_true, y_pred)

    return {
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
        "report": report
    }
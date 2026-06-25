import matplotlib.pyplot as plt
import shap

def plot_shap_importance(model, x_test, feature_names, save_path='./docs/shap_summary.png'):
    """生成 SHAP 特征重要性解释图"""
    # 对于 MLP 模型，使用 KernelExplainer；对于 XGBoost 使用 TreeExplainer
    explainer = shap.Explainer(model, x_test)
    shap_values = explainer(x_test)

    plt.figure()
    shap.summary_plot(shap_values, x_test, feature_names=feature_names, show=False)
    plt.savefig(save_path)
    plt.close()

def plot_roc_curve(fpr, tpr, roc_auc, save_path='./docs/roc_curve.png'):
    """绘制并保存 ROC 曲线"""
    plt.figure()
    plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (area = {roc_auc:.2f})')
    plt.plot([1], color='navy', lw=2, linestyle='--')
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('Receiver Operating Characteristic')
    plt.legend(loc="lower right")
    plt.savefig(save_path)
    plt.close()
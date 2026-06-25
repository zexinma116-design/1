from sklearn.cluster import KMeans
from sklearn.metrics import classification_report
from models.churn_model import ChurnMLP
from utils.data_utils import prepare_loaders
import pandas as pd
import torch
import yaml


def run_full_evaluation(config_path):
    with open(config_path, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)

    _, X_test, _, y_test = prepare_loaders(config)
    model = ChurnMLP.load('./models/best_model.pth')

    # 1. 深度评估 (用于报告 Section 6 定量分析) [2]
    model.eval()
    with torch.no_grad():
        preds = model(torch.tensor(X_test).float()).argmax(dim=1).numpy()
    print("\n分类报告:\n", classification_report(y_test, preds))

    # 2. 价值细分 (用于报告 Section 6 客户画像) [1]
    n_clusters = config['model'].get('n_clusters', 3)
    kmeans = KMeans(n_clusters=n_clusters, random_state=42)
    clusters = kmeans.fit_predict(X_test)

    # 统计各簇特征，用于撰写业务建议
    segmentation = pd.DataFrame(X_test).assign(Cluster=clusters)
    print("\n客户分群均值特征:\n", segmentation.groupby('Cluster').mean())


if __name__ == "__main__":
    run_full_evaluation('./configs/default.yaml')
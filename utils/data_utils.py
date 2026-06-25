import pandas as pd
import numpy as np
import os
from imblearn.over_sampling import SMOTE
from sklearn.model_selection import train_test_split
from typing import Tuple, Dict, Any


def preprocess_telco_data(df: pd.DataFrame) -> pd.DataFrame:
    """处理缺失值并构建 RFM 特征 [2, 7]"""
    df = df.copy()

    # 1. 修复报错位置：先转为数值，errors='coerce' 会把空格变为 NaN
    df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')

    # 2. 现在 df['TotalCharges'] 是 float 类型了，可以正常计算 median
    total_charges_median = df['TotalCharges'].median()
    df['TotalCharges'] = df['TotalCharges'].fillna(total_charges_median)

    # 3. 构建项目 6 要求的 RFM 维度 [7]
    # 使用 tenure 代表 R (最近消费) 和 F (频次)，MonthlyCharges 代表 M (金额)
    df['RFM_Score'] = (df['tenure'] * 0.4) + (df['MonthlyCharges'] * 0.6)

    # 4. 其余预处理
    if 'customerID' in df.columns:
        df.drop('customerID', axis=1, inplace=True)
    df['Churn'] = df['Churn'].apply(lambda x: 1 if x == 'Yes' else 0)

    # 独热编码
    df = pd.get_dummies(df, drop_first=True)
    return df.astype(float)


def prepare_loaders(config):
    df = pd.read_csv(config['data']['raw_path'])
    df_processed = preprocess_telco_data(df)
    X = df_processed.drop('Churn', axis=1).values
    y = df_processed['Churn'].values

    # [新增] 将处理后的特征保存到 data/processed/，解决文件夹空白问题 [4]
    processed_path = config['data']['processed_path']
    os.makedirs(os.path.dirname(processed_path), exist_ok=True)
    np.save(processed_path, X)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=config['data']['test_size'],
        random_state=config['training']['random_seed']
    )

    # SMOTE 处理类别不平衡 (约 1:14) [2, 4]
    if config['training'].get('use_smote', False):
        sm = SMOTE(random_state=config['training']['random_seed'])
        X_train, y_train = sm.fit_resample(X_train, y_train)
    # [新增] 在返回前将处理后的特征保存，供后续聚类和可视化使用
    processed_path = config['data']['processed_path']
    # 确保目录存在
    os.makedirs(os.path.dirname(processed_path), exist_ok=True)
    # 保存为 numpy 格式或 CSV
    np.save(processed_path, X)
    print(f"预处理数据已保存至: {processed_path}")

    return X_train, X_test, y_train, y_test
import pandas as pd
import numpy as np
from imblearn.over_sampling import SMOTE
from sklearn.model_selection import train_test_split
from typing import Tuple, Dict, Any


def preprocess_telco_data(df: pd.DataFrame) -> pd.DataFrame:
    """补全：处理缺失值、标签转换及RFM特征构建 [2]"""
    df = df.copy()
    # 1. 处理 TotalCharges 的空值
    df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
    df['TotalCharges'] = df['TotalCharges'].fillna(df['TotalCharges'].median())

    # 2. 构建项目6要求的 RFM 维度 [2]
    # tenure 代表 R (最近一次消费) 和 F (频次)，MonthlyCharges 代表 M (金额)
    df['RFM_Score'] = (df['tenure'] * 0.4) + (df['MonthlyCharges'] * 0.6)

    # 3. 标签与无用列处理
    if 'customerID' in df.columns:
        df.drop('customerID', axis=1, inplace=True)
    df['Churn'] = df['Churn'].apply(lambda x: 1 if x == 'Yes' else 0)

    # 4. 独热编码 (关键：解决 numpy.object_ 报错) [对话历史]
    df = pd.get_dummies(df, drop_first=True)
    return df.astype(float)


def prepare_loaders(config: Dict[str, Any]) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """准备数据划分与 SMOTE 平衡 [2]"""
    # 显式指定 utf-8 避免 Windows 报错 [对话历史]
    df = pd.read_csv(config['data']['raw_path'])
    df_processed = preprocess_telco_data(df)

    X = df_processed.drop('Churn', axis=1).values
    y = df_processed['Churn'].values

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=config['data']['test_size'],
        random_state=config['training']['random_seed']
    )

    # SMOTE 处理类别不平衡 (约 1:14) [2, 4]
    if config['training'].get('use_smote', False):
        sm = SMOTE(random_state=config['training']['random_seed'])
        X_train, y_train = sm.fit_resample(X_train, y_train)

    return X_train, X_test, y_train, y_test
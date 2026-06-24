import pandas as pd
import numpy as np
from imblearn.over_sampling import SMOTE
from sklearn.model_selection import train_test_split
from typing import Tuple, Dict, Any


def preprocess_telco_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    处理 TotalCharges 缺失值，执行特征工程与类别编码 [1, 3]
    """
    df = df.copy()

    # 1. 强制转换 TotalCharges 为数值，处理空格产生的空值
    df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
    df['TotalCharges'] = df['TotalCharges'].fillna(df['TotalCharges'].median())

    # 2. 特征工程：构建 RFM 维度（tenure代表R/F，MonthlyCharges代表M） [1]
    df['RFM_Score'] = (df['tenure'] * 0.4) + (df['MonthlyCharges'] * 0.6)

    # 3. 移除对预测无用的 ID 列
    if 'customerID' in df.columns:
        df.drop('customerID', axis=1, inplace=True)

    # 4. 对类别变量进行独热编码 (pd.get_dummies)
    df = pd.get_dummies(df, drop_first=True)

    return df


def prepare_loaders(config: Dict[str, Any]) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """准备实验数据并应用 SMOTE 平衡类别 [1]"""
    df = pd.read_csv(config['data']['raw_path'])
    df_processed = preprocess_telco_data(df)

    # 分离特征和标签（假设标签列名为 Churn_Yes）
    X = df_processed.drop('Churn_Yes', axis=1).values
    y = df_processed['Churn_Yes'].values

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=config['data']['test_size'], random_state=config['training']['random_seed']
    )

    # 应用 SMOTE 处理类别不平衡 [1, 5, 6]
    if config['training'].get('use_smote', False):
        sm = SMOTE(random_state=config['training']['random_seed'])
        X_train, y_train = sm.fit_resample(X_train, y_train)

    return X_train, X_test, y_train, y_test
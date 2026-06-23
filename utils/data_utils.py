import pandas as pd
import numpy as np
from imblearn.over_sampling import SMOTE
from sklearn.model_selection import train_test_split
from typing import Tuple, Dict, Any


def preprocess_telco_data(df: pd.DataFrame) -> pd.DataFrame:
    """处理 TotalCharges 的空格及类型转换 [4, 5]"""
    df = df.copy()
    # 强制转换 TotalCharges 为数值，处理空格导致的空值
    df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
    df['TotalCharges'] = df['TotalCharges'].fillna(df['TotalCharges'].median())

    # 构建简易 RFM 特征：Tenure(R/F), MonthlyCharges(M) [2]
    df['RFM_Score'] = (df['tenure'] * 0.4) + (df['MonthlyCharges'] * 0.6)

    # 丢弃 ID 列并进行独热编码
    df.drop('customerID', axis=1, inplace=True)
    return pd.get_dummies(df, drop_first=True)


def prepare_loaders(config: Dict[str, Any]) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """准备实验数据"""
    df = pd.read_csv(config['data']['raw_path'])
    df_processed = preprocess_telco_data(df)

    X = df_processed.drop('Churn_Yes', axis=1).values
    y = df_processed['Churn_Yes'].values

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=config['data']['test_size'], random_state=42
    )

    # SMOTE 处理类别不平衡 [2]
    if config['training']['use_smote']:
        sm = SMOTE(random_state=42)
        X_train, y_train = sm.fit_resample(X_train, y_train)

    return X_train, X_test, y_train, y_test

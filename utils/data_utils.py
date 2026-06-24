import pandas as pd
import numpy as np
from imblearn.over_sampling import SMOTE
from sklearn.model_selection import train_test_split
from typing import Tuple, Dict, Any


def preprocess_telco_data(df: pd.DataFrame) -> pd.DataFrame:
    """处理缺失值、转换标签并执行独热编码"""
    df = df.copy()

    # 1. 强制转换 TotalCharges 为数值，处理空格产生的空值 [5]
    df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
    df['TotalCharges'] = df['TotalCharges'].fillna(df['TotalCharges'].median())

    # 2. 移除对预测无用的 ID 列 [1]
    if 'customerID' in df.columns:
        df.drop('customerID', axis=1, inplace=True)

    # 3. 将目标变量 Churn 转换为数值 (Yes=1, No=0)
    if 'Churn' in df.columns:
        df['Churn'] = df['Churn'].apply(lambda x: 1 if x == 'Yes' else 0)

    # 4. 关键步骤：对所有类别变量进行独热编码
    # 这会将字符串列转换为多个 0/1 列，解决 numpy.object_ 问题
    df = pd.get_dummies(df, drop_first=True)

    # 确保所有列都是数值类型
    return df.astype(float)


def prepare_loaders(config: Dict[str, Any]) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """准备实验数据并应用 SMOTE"""
    df = pd.read_csv(config['data']['raw_path'])
    df_processed = preprocess_telco_data(df)

    # 假设标签列在独热编码后名为 'Churn' (如果没被编码) 或 'Churn_Yes'
    target_col = 'Churn' if 'Churn' in df_processed.columns else 'Churn_Yes'

    X = df_processed.drop(target_col, axis=1).values
    y = df_processed[target_col].values

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=config['data']['test_size'], random_state=config['training']['random_seed']
    )

    # 应用 SMOTE 处理类别不平衡 [6]
    if config['training'].get('use_smote', False):
        sm = SMOTE(random_state=config['training']['random_seed'])
        X_train, y_train = sm.fit_resample(X_train, y_train)

    return X_train, X_test, y_train, y_test
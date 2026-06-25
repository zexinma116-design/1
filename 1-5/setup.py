from setuptools import setup, find_packages

setup(
    name="Project6_Telco_Churn",
    version="1.0.0",
    packages=find_packages(),
    install_requires=[
        'torch>=2.0.0',
        'pandas>=1.3.0',
        'scikit-learn',
        'shap',
        'PyYAML',
        'matplotlib'
    ],
    author="Your Name & Member B Name",
    description="电信客户流失预测与价值细分系统"
)
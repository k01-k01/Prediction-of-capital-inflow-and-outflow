# 资金流入流出预测竞赛项目

本项目是用于预测天弘基金余额宝资金流入流出情况的竞赛项目。通过分析历史数据，预测未来30天的申购和赎回金额。

## 项目概述

该项目基于用户余额数据、银行同业拆借利率（Shibor）以及余额宝每日万份收益等数据，使用机器学习方法预测未来30天的资金流入（申购金额）和流出（赎回金额）情况。

## 文件结构

```
.
├── predict.py                 # 主预测脚本
├── test.py                    # 测试脚本
├── comp_predict_table.csv     # 预测结果文件
├── README.md                  # 项目说明文档
└── Purchase_Redemption_Data/  # 数据文件夹
    ├── user_balance_table.csv     # 用户余额表
    ├── mfd_bank_shibor.csv        # 银行同业拆借利率表
    ├── mfd_day_share_interest.csv # 余额宝每日万份收益表
    └── user_profile_table.csv     # 用户基本信息表
```

## 算法说明

### 特征工程

1. **时间特征**：
   - 星期几、月中第几天、月份
   - 是否为周末、月初、月末、季度初、季度末等

2. **滞后特征**：
   - 前1、2、3、5、7天的申购和赎回金额

3. **移动平均特征**：
   - 3、7、14天的移动平均申购和赎回金额

4. **差分特征**：
   - 1天和7天的差分特征，反映变化趋势

5. **趋势特征**：
   - 7天和14天的趋势特征，使用线性回归斜率计算

### 模型选择

使用了多种机器学习模型进行集成学习：

1. **随机森林回归器**（RandomForestRegressor）
2. **梯度提升回归器**（GradientBoostingRegressor）
3. **岭回归**（Ridge Regression）

### 模型融合

采用简单的平均融合策略，对多个模型的预测结果进行平均，以提高预测的稳定性和准确性。

## 使用方法

1. 确保已安装所需依赖：
   ```bash
   pip install pandas numpy scikit-learn
   ```

2. 运行预测脚本：
   ```bash
   python predict.py
   ```

3. 查看生成的预测结果文件 `comp_predict_table.csv`

## 结果格式

预测结果将保存在 `comp_predict_table.csv` 文件中，格式如下：
```
date,total_purchase_amt,total_redeem_amt
20140901,50000000,30000000
...
```

## 评估指标

使用均方根误差（RMSE）作为评估指标：
```
RMSE = sqrt(1/n * Σ(yi - ŷi)²)
```

其中 yi 是实际值，ŷi 是预测值，n 是样本数量。
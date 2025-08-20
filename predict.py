import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import warnings
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
warnings.filterwarnings('ignore')

# 特征工程
def feature_engineering():
    print("开始特征工程...")
    
    # 读取数据
    user_balance = pd.read_csv('Purchase_Redemption_Data/user_balance_table.csv')
    shibor = pd.read_csv('Purchase_Redemption_Data/mfd_bank_shibor.csv')
    interest = pd.read_csv('Purchase_Redemption_Data/mfd_day_share_interest.csv')
    
    # 转换日期格式
    user_balance['report_date'] = pd.to_datetime(user_balance['report_date'], format='%Y%m%d')
    shibor['mfd_date'] = pd.to_datetime(shibor['mfd_date'], format='%Y%m%d')
    interest['mfd_date'] = pd.to_datetime(interest['mfd_date'], format='%Y%m%d')
    
    # 按日期聚合申购和赎回总量
    daily_data = user_balance.groupby('report_date').agg({
        'total_purchase_amt': 'sum',
        'total_redeem_amt': 'sum'
    }).reset_index()
    
    # 合并利率和收益数据
    daily_data = daily_data.merge(shibor[['mfd_date', 'Interest_1_M', 'Interest_3_M']], 
                                  left_on='report_date', right_on='mfd_date', how='left')
    daily_data = daily_data.merge(interest[['mfd_date', 'mfd_7daily_yield']], 
                                  left_on='report_date', right_on='mfd_date', how='left')
    
    daily_data.drop(['mfd_date_x', 'mfd_date_y'], axis=1, inplace=True)
    
    # 创建时间特征
    daily_data['day_of_week'] = daily_data['report_date'].dt.dayofweek
    daily_data['day_of_month'] = daily_data['report_date'].dt.day
    daily_data['month'] = daily_data['report_date'].dt.month
    daily_data['is_weekend'] = ((daily_data['report_date'].dt.dayofweek) // 5 == 1).astype(int)
    
    # 创建滞后特征 - 更关注近期变化
    for i in [1, 2, 3, 5, 7]:
        daily_data[f'purchase_lag_{i}'] = daily_data['total_purchase_amt'].shift(i)
        daily_data[f'redeem_lag_{i}'] = daily_data['total_redeem_amt'].shift(i)
    
    # 创建移动平均特征 - 短期、中期、长期趋势
    for i in [3, 7, 14]:
        daily_data[f'purchase_ma_{i}'] = daily_data['total_purchase_amt'].rolling(window=i).mean()
        daily_data[f'redeem_ma_{i}'] = daily_data['total_redeem_amt'].rolling(window=i).mean()
    
    # 创建差分特征 - 反映变化趋势
    daily_data['purchase_diff_1'] = daily_data['total_purchase_amt'].diff(1)
    daily_data['redeem_diff_1'] = daily_data['total_redeem_amt'].diff(1)
    daily_data['purchase_diff_7'] = daily_data['total_purchase_amt'].diff(7)
    daily_data['redeem_diff_7'] = daily_data['total_redeem_amt'].diff(7)
    
    # 创建比率特征 - 反映相对变化
    daily_data['purchase_ma_ratio_7_14'] = daily_data['purchase_ma_7'] / (daily_data['purchase_ma_14'] + 1e-8)
    daily_data['redeem_ma_ratio_7_14'] = daily_data['redeem_ma_7'] / (daily_data['redeem_ma_14'] + 1e-8)
    
    # 创建趋势特征 - 线性回归斜率近似
    for window in [7, 14]:
        # 申购趋势
        daily_data[f'purchase_trend_{window}'] = daily_data['total_purchase_amt'].rolling(window=window).apply(
            lambda x: np.polyfit(range(len(x)), x, 1)[0] if len(x) == window else 0, raw=False)
        # 赎回趋势
        daily_data[f'redeem_trend_{window}'] = daily_data['total_redeem_amt'].rolling(window=window).apply(
            lambda x: np.polyfit(range(len(x)), x, 1)[0] if len(x) == window else 0, raw=False)
    
    return daily_data

# 模型定义
def train_models(data):
    print("开始模型训练和调参...")
    
    # 准备特征和目标变量
    feature_cols = [col for col in data.columns if col not in ['report_date', 'total_purchase_amt', 'total_redeem_amt']]
    
    # 去除包含NaN的行
    train_data = data.dropna()
    
    X_purchase = train_data[feature_cols]
    y_purchase = train_data['total_purchase_amt']
    
    X_redeem = train_data[feature_cols]
    y_redeem = train_data['total_redeem_amt']
    
    # 数据标准化
    scaler_purchase = StandardScaler()
    scaler_redeem = StandardScaler()
    X_purchase_scaled = scaler_purchase.fit_transform(X_purchase)
    X_redeem_scaled = scaler_redeem.fit_transform(X_redeem)
    
    # 分割训练集和验证集
    X_train_p, X_val_p, y_train_p, y_val_p = train_test_split(X_purchase_scaled, y_purchase, test_size=0.2, random_state=42)
    X_train_r, X_val_r, y_train_r, y_val_r = train_test_split(X_redeem_scaled, y_redeem, test_size=0.2, random_state=42)
    
    # 初始化模型 - 使用更适合时间序列的模型
    models = {
        'rf_purchase': RandomForestRegressor(n_estimators=150, max_depth=8, min_samples_split=5, random_state=42, n_jobs=-1),
        'gb_purchase': GradientBoostingRegressor(n_estimators=150, max_depth=5, learning_rate=0.1, random_state=42),
        'ridge_purchase': Ridge(alpha=1.0),
        'rf_redeem': RandomForestRegressor(n_estimators=150, max_depth=8, min_samples_split=5, random_state=42, n_jobs=-1),
        'gb_redeem': GradientBoostingRegressor(n_estimators=150, max_depth=5, learning_rate=0.1, random_state=42),
        'ridge_redeem': Ridge(alpha=1.0)
    }
    
    # 训练模型
    scalers = {
        'purchase': scaler_purchase,
        'redeem': scaler_redeem
    }
    
    for name, model in models.items():
        if 'purchase' in name:
            model.fit(X_train_p, y_train_p)
        else:
            model.fit(X_train_r, y_train_r)
        print(f"{name} 训练完成")
    
    # 验证模型
    scores = {}
    for name, model in models.items():
        if 'purchase' in name:
            pred = model.predict(X_val_p)
            mse = mean_squared_error(y_val_p, pred)
        else:
            pred = model.predict(X_val_r)
            mse = mean_squared_error(y_val_r, pred)
        scores[name] = mse
        print(f"{name} MSE: {mse}")
    
    return models, feature_cols, scalers

# 模型融合
def ensemble_predict(models, X, model_type):
    predictions = []
    
    # 只选择对应类型的模型
    type_models = {k: v for k, v in models.items() if model_type in k}
    
    for name, model in type_models.items():
        pred = model.predict(X)
        predictions.append(pred)
    
    # 简单平均融合
    if len(predictions) > 0:
        final_pred = np.mean(predictions, axis=0)
    else:
        final_pred = np.zeros(X.shape[0])
        
    return final_pred

# 预测未来30天
def predict_future(data, models, feature_cols, scalers):
    print("开始预测未来30天...")
    
    # 获取最后一天的日期
    last_date = data['report_date'].max()
    
    # 构建未来30天的日期
    future_dates = [(last_date + timedelta(days=i)).strftime('%Y%m%d') for i in range(1, 31)]
    
    # 复制最后几行数据作为预测基础
    future_data = data.tail(60).copy()  # 使用最近60天数据
    
    purchase_preds = []
    redeem_preds = []
    
    # 逐日预测
    for i in range(30):
        # 获取当前用于预测的特征
        current_features = future_data[feature_cols].tail(1)
        
        # 处理NaN值 - 使用前向填充和均值填充结合
        if current_features.isnull().any().any():
            # 前向填充
            current_features = current_features.fillna(method='ffill')
            # 仍然存在的NaN用均值填充
            if current_features.isnull().any().any():
                mean_values = future_data[feature_cols].mean()
                current_features = current_features.fillna(mean_values)
        
        # 标准化特征
        current_features_purchase = scalers['purchase'].transform(current_features)
        current_features_redeem = scalers['redeem'].transform(current_features)
        
        # 预测
        purchase_pred = ensemble_predict(models, current_features_purchase, 'purchase')[0]
        redeem_pred = ensemble_predict(models, current_features_redeem, 'redeem')[0]
        
        # 确保预测值不为负数
        purchase_pred = max(0, purchase_pred)
        redeem_pred = max(0, redeem_pred)
        
        purchase_preds.append(int(purchase_pred))
        redeem_preds.append(int(redeem_pred))
        
        # 构造新行添加到future_data中，用于下一次预测
        new_row = future_data.tail(1).copy()
        new_row['report_date'] = new_row['report_date'] + timedelta(days=1)
        new_row['total_purchase_amt'] = purchase_pred
        new_row['total_redeem_amt'] = redeem_pred
        
        # 更新滞后特征
        for j in [1, 2, 3, 5, 7]:
            new_row[f'purchase_lag_{j}'] = future_data['total_purchase_amt'].iloc[-j] if len(future_data) >= j else purchase_pred
            new_row[f'redeem_lag_{j}'] = future_data['total_redeem_amt'].iloc[-j] if len(future_data) >= j else redeem_pred
        
        # 更新移动平均特征
        for j in [3, 7, 14]:
            if len(future_data) >= j:
                new_row[f'purchase_ma_{j}'] = future_data['total_purchase_amt'].tail(j).mean()
                new_row[f'redeem_ma_{j}'] = future_data['total_redeem_amt'].tail(j).mean()
            else:
                new_row[f'purchase_ma_{j}'] = purchase_pred
                new_row[f'redeem_ma_{j}'] = redeem_pred
        
        # 更新差分特征
        new_row['purchase_diff_1'] = purchase_pred - future_data['total_purchase_amt'].iloc[-1]
        new_row['redeem_diff_1'] = redeem_pred - future_data['total_redeem_amt'].iloc[-1]
        if len(future_data) >= 7:
            new_row['purchase_diff_7'] = purchase_pred - future_data['total_purchase_amt'].iloc[-7]
            new_row['redeem_diff_7'] = redeem_pred - future_data['total_redeem_amt'].iloc[-7]
        else:
            new_row['purchase_diff_7'] = new_row['purchase_diff_1']
            new_row['redeem_diff_7'] = new_row['redeem_diff_1']
            
        # 更新比率特征
        if len(future_data) >= 14:
            ma7_p = future_data['total_purchase_amt'].tail(7).mean()
            ma14_p = future_data['total_purchase_amt'].tail(14).mean()
            ma7_r = future_data['total_redeem_amt'].tail(7).mean()
            ma14_r = future_data['total_redeem_amt'].tail(14).mean()
        else:
            ma7_p = ma14_p = purchase_pred
            ma7_r = ma14_r = redeem_pred
            
        new_row['purchase_ma_ratio_7_14'] = ma7_p / (ma14_p + 1e-8)
        new_row['redeem_ma_ratio_7_14'] = ma7_r / (ma14_r + 1e-8)
        
        # 更新趋势特征
        def calc_trend(values):
            if len(values) < 2:
                return 0
            try:
                return np.polyfit(range(len(values)), values, 1)[0]
            except:
                return 0
                
        for window in [7, 14]:
            if len(future_data) >= window:
                purchase_values = future_data['total_purchase_amt'].tail(window)
                redeem_values = future_data['total_redeem_amt'].tail(window)
                new_row[f'purchase_trend_{window}'] = calc_trend(purchase_values)
                new_row[f'redeem_trend_{window}'] = calc_trend(redeem_values)
            else:
                new_row[f'purchase_trend_{window}'] = 0
                new_row[f'redeem_trend_{window}'] = 0
        
        # 更新时间特征
        new_row['day_of_week'] = new_row['report_date'].dt.dayofweek.iloc[0]
        new_row['day_of_month'] = new_row['report_date'].dt.day.iloc[0]
        new_row['month'] = new_row['report_date'].dt.month.iloc[0]
        new_row['is_weekend'] = int((new_row['report_date'].dt.dayofweek.iloc[0]) // 5 == 1)
        
        future_data = pd.concat([future_data, new_row], ignore_index=True)
    
    return future_dates, purchase_preds, redeem_preds

# 生成提交文件
def generate_submission(dates, purchase_preds, redeem_preds):
    print("生成提交文件...")
    
    submission = pd.DataFrame({
        'date': dates,
        'total_purchase_amt': purchase_preds,
        'total_redeem_amt': redeem_preds
    })
    
    submission.to_csv('comp_predict_table.csv', index=False, header=False)
    print("预测结果已保存到 comp_predict_table.csv")

# 主函数
def main():
    # 特征工程
    data = feature_engineering()
    
    # 模型训练和调参
    models, feature_cols, scalers = train_models(data)
    
    # 预测未来30天
    dates, purchase_preds, redeem_preds = predict_future(data, models, feature_cols, scalers)
    
    # 生成提交文件
    generate_submission(dates, purchase_preds, redeem_preds)
    
    # 显示预测结果
    result = pd.DataFrame({
        'date': dates,
        'total_purchase_amt': purchase_preds,
        'total_redeem_amt': redeem_preds
    })
    
    print("\n未来30天预测结果预览:")
    print(result.head(10))

if __name__ == "__main__":
    main()
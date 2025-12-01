import requests
import pandas as pd
import time
import random
from datetime import datetime, timedelta
import streamlit as st
from pathlib import Path
import altair as alt
import numpy as np
from sklearn.preprocessing import MinMaxScaler
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
from bs4 import BeautifulSoup   
from fontTools.misc.plistlib import end_date

BASE_DIR = Path().parent
DATA_DIR = BASE_DIR / "data"
CSV_PATH = DATA_DIR / "records.csv"
DATA_DIR.mkdir(parents=True, exist_ok=True)

def get_stock_history(stock_code, start_date, end_date):
    """
    抓取股票历史数据（支持沪深A股）
    :param stock_code: 股票代码（如 "sh600519" 贵州茅台）
    :param start_date: 开始日期 "20230101"
    :param end_date: 结束日期 "20231231"
    :return: DataFrame格式数据
    """
    url = f"http://money.finance.sina.com.cn/quotes_service/api/json_v2.php/CN_MarketData.getKLineData"
    params = {
    "symbol": stock_code,
    "scale": 240,  # 日线数据
    "ma": "no",
    "datalen": 1024  # 最大返回条数
    }

    try:
        headers = {
        "User - Agent": "Mozilla/5.0(Windows NT 10.0;Win64;x64) AppleWebKit/537.36"
        }
        response = requests.get(url, params=params, headers=headers, timeout=15)
        data = response.json()

        df = pd.DataFrame(data)
        df["day"] = pd.to_datetime(df["day"])
        df.rename(columns={
        "day": "日期",
        "open": "开盘价",
        "high": "最高价",
        "low": "最低价",
        "close": "收盘价",
        "volume": "成交量"
        }, inplace = True)

        # 数据类型转换
        df = df.astype({
        "开盘价": "float", "最高价": "float", "最低价": "float",
        "收盘价": "float", "成交量": "float"
        })

        # 日期范围过滤（新浪接口可能返回多余数据）
        mask = (df["日期"] >= pd.to_datetime(start_date)) & (df["日期"] <= pd.to_datetime(end_date))
        return df[mask].sort_values("日期")

    except Exception as e:
        st.error(f"历史数据抓取失败: {e}")
        st.stop()

def predict_stock_price(stock_history, days_to_predict=5, feature_days=10):  # 减少feature_days以避免数据稀疏
    """
    预测股票未来价格
    :param stock_history: 历史股票数据
    :param days_to_predict: 预测未来天数
    :param feature_days: 用于预测的历史天数
    :return: 预测结果DataFrame和模型评估指标
    """
    try:
        # 创建特征和标签
        df = stock_history.copy()
        df['日期'] = pd.to_datetime(df['日期'])
        
        # 使用收盘价作为预测目标
        data = df[['日期', '收盘价']].copy()
        
        # 确保收盘价是数值类型
        data['收盘价'] = pd.to_numeric(data['收盘价'], errors='coerce')
        
        # 创建时间序列特征 - 使用较少的天数以避免数据稀疏
        for i in range(1, min(feature_days, 10) + 1):  # 最多使用10个lag特征
            data[f'close_lag_{i}'] = data['收盘价'].shift(i)
        
        # 创建移动平均特征
        data['ma5'] = data['收盘价'].rolling(window=5).mean()
        data['ma20'] = data['收盘价'].rolling(window=20).mean()
        
        # 删除包含NaN的行
        data = data.dropna()
        
        if len(data) < 20:  # 数据不足时返回
            return None, {"error": "历史数据不足，无法进行预测"}
        
        # 准备特征和目标变量
        X = data.drop(['日期', '收盘价'], axis=1)
        y = data['收盘价']
        
        # 确保特征数据是数值类型且形状一致
        X = X.astype(float)
        
        # 数据归一化
        scaler = MinMaxScaler()
        X_scaled = scaler.fit_transform(X.values)  # 使用.values确保是numpy数组
        
        # 划分训练集和测试集
        train_size = int(len(X_scaled) * 0.8)
        X_train, X_test = X_scaled[:train_size], X_scaled[train_size:]
        y_train, y_test = y[:train_size], y[train_size:]
        
        # 训练线性回归模型
        model = LinearRegression()
        model.fit(X_train, y_train)
        
        # 预测测试集
        y_pred = model.predict(X_test)
        
        # 计算模型评估指标
        mse = mean_squared_error(y_test, y_pred)
        rmse = np.sqrt(mse)
        r2 = r2_score(y_test, y_pred)
        
        metrics = {
            "mse": mse,
            "rmse": rmse,
            "r2": r2,
            "train_samples": len(X_train),
            "test_samples": len(X_test)
        }
        
        # 准备预测未来数据
        last_features = X.iloc[-1].values.reshape(1, -1)
        last_features_scaled = scaler.transform(last_features)
        
        predictions = []
        last_date = df['日期'].iloc[-1]
        
        # 预测未来价格
        for i in range(days_to_predict):
            # 预测下一天价格
            next_pred = model.predict(last_features_scaled)[0]
            predictions.append(next_pred)
            
            # 更新特征（将最新预测值加入特征的最前面，其他特征依次后移）
            # 确保new_features是一维数组
            new_features = np.roll(last_features[0], shift=1)  # 使用last_features[0]获取一维数组
            new_features[0] = next_pred  # 更新最前面的特征为最新预测
            
            # 更新移动平均（简化处理）- 确保计算正确且结果为标量
            recent_predictions = predictions[-5:] if len(predictions)>=5 else predictions + [last_features[0, 0]]*(5-len(predictions))
            new_features[-2] = np.mean(recent_predictions)
            
            recent_predictions_20 = predictions[-min(len(predictions), 20):]
            if len(recent_predictions_20) < 20:
                recent_predictions_20 = recent_predictions_20 + [last_features[0, 0]]*(20-len(recent_predictions_20))
            new_features[-1] = np.mean(recent_predictions_20)
            
            last_features = new_features.reshape(1, -1)  # 重塑为二维数组
            last_features_scaled = scaler.transform(last_features)
        
        # 创建预测结果DataFrame
        future_dates = [last_date + timedelta(days=i+1) for i in range(days_to_predict)]
        prediction_df = pd.DataFrame({
            '日期': future_dates,
            '预测收盘价': predictions,
            '类型': '预测'
        })
        
        return prediction_df, metrics
    
    except Exception as e:
        return None, {"error": f"预测失败: {str(e)}"}

def fetch_eps_data(stock_code):
    """
    尝试从网络获取EPS数据
    :param stock_code: 股票代码
    :return: 包含EPS数据的字典
    """
    try:
        url = f"https://finance.sina.com.cn/realstock/company/{stock_code}/nc.shtml"  # 示例：新浪财经个股页面
        headers = {'User-Agent': 'Mozilla/5.0'}
        response = requests.get(url, headers=headers)
        soup = BeautifulSoup(response.text, 'html.parser')
        
        # 尝试多种方式查找EPS数据
        # 方法1: 查找特定class
        eps_tag = soup.find('span', {'class': 'eps_value'})
        if eps_tag:
            return {'stock_code': stock_code, 'eps': eps_tag.text}
        
        # 方法2: 查找包含'EPS'文本的元素
        eps_elements = soup.find_all(text=lambda text: text and 'EPS' in text)
        for elem in eps_elements:
            parent = elem.parent
            # 尝试找到相邻的数值
            next_sibling = parent.next_sibling
            if next_sibling and next_sibling.string:
                # 提取数字部分
                import re
                numbers = re.findall(r'\d+\.?\d*', next_sibling.string)
                if numbers:
                    return {'stock_code': stock_code, 'eps': numbers[0]}
        
        # 如果都找不到，返回N/A
        return {'stock_code': stock_code, 'eps': 'N/A'}
    except Exception as e:
        # 出错时返回N/A，但不抛出异常以避免程序中断
        print(f"获取EPS数据时出错: {e}")
        return {'stock_code': stock_code, 'eps': 'N/A'}

def calculate_pe_ratio(stock_history, stock_code):
    """
    计算股票的市盈率(PE)
    使用fetch_eps_data获取EPS数据，如果失败则使用模拟方法
    
    :param stock_history: 历史股票数据
    :param stock_code: 股票代码
    :return: 包含PE值的DataFrame
    """
    try:
        df = stock_history.copy()
        df['日期'] = pd.to_datetime(df['日期'])
        
        # 尝试获取真实EPS数据
        eps_data = fetch_eps_data(stock_code)
        real_eps = eps_data.get('eps', 'N/A')
        
        # 处理获取到的EPS数据
        if real_eps != 'N/A' and real_eps != '' and real_eps != 'None':
            try:
                # 转换EPS为浮点数
                eps_value = float(real_eps.replace(',', '').strip())
                if eps_value > 0:  # 确保EPS为正数
                    # 使用获取的EPS计算PE
                    df['市盈率(PE)'] = df['收盘价'] / eps_value
                    df['每股收益(EPS)'] = eps_value
                    
                    # 确保PE值在合理范围内
                    df['市盈率(PE)'] = df['市盈率(PE)'].apply(lambda x: max(5, min(100, x)))
                    
                    st.info(f"使用真实EPS数据计算PE: {eps_value}")
                    return df[['日期', '收盘价', '市盈率(PE)', '每股收益(EPS)']]
            except ValueError:
                # EPS无法转换为数字，使用备选方法
                pass
        
        # 如果无法获取真实EPS数据，使用模拟方法作为备选
        st.info("使用模拟方法计算PE")
        return calculate_pe_simulation(df)
    
    except Exception as e:
        st.error(f"计算PE失败: {str(e)}")
        return None

def calculate_pe_simulation(df):
    """
    使用模拟方法计算PE（作为备选方案）
    
    :param df: 股票数据
    :return: 包含模拟PE值的DataFrame
    """
    # 基于价格波动性模拟PE
    price_volatility = df['收盘价'].pct_change().std()
    
    # 假设平均PE在10-30之间，根据价格波动性调整
    base_pe = 20  # 基础PE值
    adjusted_pe = base_pe * (1 - price_volatility * 5)  # 波动性越大，PE越低
    industry_pe = max(10, min(30, adjusted_pe))
    
    # 为每一天生成一个围绕行业平均PE波动的PE值
    np.random.seed(42)  # 设置随机种子以确保可重复性
    pe_values = []
    
    for i, row in df.iterrows():
        # 生成一个在行业平均PE上下波动的PE值
        pe = industry_pe * (1 + np.random.normal(0, 0.1))  # 10%的随机波动
        pe = max(5, min(100, pe))  # 限制PE在合理范围内
        pe_values.append(pe)
    
    df['市盈率(PE)'] = pe_values
    
    # 根据PE和价格反推模拟的EPS
    df['每股收益(EPS)'] = df['收盘价'] / df['市盈率(PE)']
    
    return df[['日期', '收盘价', '市盈率(PE)', '每股收益(EPS)']]

def calculate_equity_risk_premium(stock_history, risk_free_rate=0.025):
    """
    计算股权风险溢价
    
    股权风险溢价(ERP) = 股票年化收益率 - 无风险利率
    
    :param stock_history: 历史股票数据
    :param risk_free_rate: 无风险利率（默认为2.5%，可使用国债收益率）
    :return: 包含股权风险溢价的DataFrame和平均股权风险溢价
    """
    try:
        df = stock_history.copy()
        df['日期'] = pd.to_datetime(df['日期'])
        
        # 计算每日收益率
        df['日收益率'] = df['收盘价'].pct_change()
        
        # 计算滚动年化收益率（使用过去252个交易日，即一年的交易日）
        window = min(252, len(df) - 1)  # 确保窗口大小不超过数据长度
        if window > 0:
            df['滚动年化收益率'] = df['日收益率'].rolling(window=window).mean() * 252
        else:
            df['滚动年化收益率'] = 0
        
        # 计算股权风险溢价
        df['股权风险溢价(ERP)'] = df['滚动年化收益率'] - risk_free_rate
        
        # 计算平均股权风险溢价
        avg_erp = df['股权风险溢价(ERP)'].mean()
        
        # 添加风险评估列
        df['风险评估'] = df['股权风险溢价(ERP)'].apply(lambda x: 
            '低风险' if x < 0.04 else 
            '中风险' if x < 0.08 else '高风险')
        
        # 处理异常值
        df['股权风险溢价(ERP)'] = df['股权风险溢价(ERP)'].apply(lambda x: max(-0.2, min(0.5, x)))
        
        st.info(f"计算完成，平均股权风险溢价: {avg_erp:.4f} ({avg_erp*100:.2f}%)")
        return df[['日期', '收盘价', '滚动年化收益率', '股权风险溢价(ERP)', '风险评估']], avg_erp
    
    except Exception as e:
        st.error(f"计算股权风险溢价失败: {str(e)}")
        return None, None

def get_risk_free_rate():
    """
    获取当前的无风险利率（尝试从网络获取，如果失败则使用默认值）
    
    :return: 无风险利率
    """
    try:
        # 尝试获取中国10年期国债收益率
        url = "https://www.chinamoney.com.cn/fe/chinamoney/rmb/marketdata"
        headers = {'User-Agent': 'Mozilla/5.0'}
        response = requests.get(url, headers=headers, timeout=5)
        
        # 简化处理：如果获取成功且有返回数据，使用返回值的一部分作为风险利率
        # 注意：这里是模拟实现，实际应用中需要根据真实网站结构解析数据
        if response.status_code == 200:
            # 这里仅作为示例，实际需要根据网页结构调整解析逻辑
            # 为了稳定运行，我们返回一个合理的默认值
            return 0.025  # 假设2.5%
        else:
            return 0.025  # 默认无风险利率
    
    except Exception as e:
        print(f"获取无风险利率时出错: {e}")
        return 0.025  # 出错时返回默认值

def generate_investment_advice(pe_data, erp_data, price_change_percent):
    """
    基于PE、ERP和价格预测等指标生成投资建议
    
    :param pe_data: 市盈率数据
    :param erp_data: 股权风险溢价数据
    :param price_change_percent: 价格预测变化百分比
    :return: 投资评分和评估因子列表
    """
    try:
        # 初始化评分
        investment_score = 0
        factors = []
        
        # PE分析
        if pe_data is not None and '市盈率(PE)' in pe_data.columns:
            latest_pe = pe_data['市盈率(PE)'].iloc[-1]
            avg_pe = pe_data['市盈率(PE)'].mean()
            
            # PE评估标准
            if latest_pe < 10:
                factors.append({"name": "市盈率", "value": f"{latest_pe:.2f}", "comment": "低估", "score": 2})
                investment_score += 2
            elif 10 <= latest_pe < 20:
                factors.append({"name": "市盈率", "value": f"{latest_pe:.2f}", "comment": "合理", "score": 1})
                investment_score += 1
            elif 20 <= latest_pe < 30:
                factors.append({"name": "市盈率", "value": f"{latest_pe:.2f}", "comment": "略高", "score": 0})
            else:
                factors.append({"name": "市盈率", "value": f"{latest_pe:.2f}", "comment": "高估", "score": -1})
                investment_score -= 1
            
            # 与历史平均比较
            if latest_pe < avg_pe * 0.8:
                factors[-1]["comment"] += "，低于历史平均"
                investment_score += 1
            elif latest_pe > avg_pe * 1.2:
                factors[-1]["comment"] += "，高于历史平均"
                investment_score -= 1
        
        # ERP分析
        if erp_data is not None and '股权风险溢价(ERP)' in erp_data.columns:
            latest_erp = erp_data['股权风险溢价(ERP)'].iloc[-1]
            
            # ERP评估标准
            if latest_erp > 0.15:
                factors.append({"name": "股权风险溢价", "value": f"{latest_erp:.2%}", "comment": "风险高但收益预期高", "score": 1})
                investment_score += 1
            elif latest_erp > 0.08:
                factors.append({"name": "股权风险溢价", "value": f"{latest_erp:.2%}", "comment": "风险收益比合理", "score": 2})
                investment_score += 2
            elif latest_erp > 0.04:
                factors.append({"name": "股权风险溢价", "value": f"{latest_erp:.2%}", "comment": "风险适中", "score": 1})
                investment_score += 1
            elif latest_erp > 0:
                factors.append({"name": "股权风险溢价", "value": f"{latest_erp:.2%}", "comment": "风险较低但收益有限", "score": 0})
            else:
                factors.append({"name": "股权风险溢价", "value": f"{latest_erp:.2%}", "comment": "风险溢价为负", "score": -2})
                investment_score -= 2
        
        # 价格预测趋势分析
        if price_change_percent is not None:
            if price_change_percent > 10:
                factors.append({"name": "价格预测趋势", "value": f"{price_change_percent:.2f}%", "comment": "大幅上涨", "score": 2})
                investment_score += 2
            elif price_change_percent > 5:
                factors.append({"name": "价格预测趋势", "value": f"{price_change_percent:.2f}%", "comment": "明显上涨", "score": 1})
                investment_score += 1
            elif price_change_percent >= 0:
                factors.append({"name": "价格预测趋势", "value": f"{price_change_percent:.2f}%", "comment": "小幅上涨", "score": 0})
            elif price_change_percent > -5:
                factors.append({"name": "价格预测趋势", "value": f"{price_change_percent:.2f}%", "comment": "小幅下跌", "score": -1})
                investment_score -= 1
            else:
                factors.append({"name": "价格预测趋势", "value": f"{price_change_percent:.2f}%", "comment": "明显下跌", "score": -2})
                investment_score -= 2
        
        return investment_score, factors
    except Exception as e:
        return 0, [{"name": "错误", "value": "N/A", "comment": f"计算出错: {str(e)}", "score": 0}]

def show_investment_advice(stock_code, pe_data, erp_data, price_change_percent, historical_data=None):
    """
    在Streamlit界面上显示投资建议分析
    
    :param stock_code: 股票代码
    :param pe_data: 市盈率数据
    :param erp_data: 股权风险溢价数据
    :param price_change_percent: 价格预测变化百分比
    :param historical_data: 历史数据
    """
    try:
        st.write("### 投资建议分析")
        
        # 调用投资建议生成函数
        investment_score, factors = generate_investment_advice(pe_data, erp_data, price_change_percent)
        
        # 显示评估因子分析
        st.write("#### 评估因子分析")
        
        # 创建评估因子表格
        import pandas as pd
        eval_df = pd.DataFrame(factors)
        st.dataframe(eval_df[["name", "value", "comment", "score"]], width='stretch')
        
        # 显示综合投资建议
        st.write("#### 综合投资建议")
        
        # 根据得分给出建议
        if investment_score >= 4:
            st.success("### 🟢 强烈推荐")
            st.write("基于综合分析，该股票展现出良好的投资价值。各项指标均处于有利水平，未来预期表现良好。")
        elif investment_score >= 2:
            st.info("### 🟡 适度推荐")
            st.write("该股票具有一定投资价值，部分指标表现良好，但建议关注可能的风险因素。")
        elif investment_score >= -1:
            st.warning("### 🟠 观望建议")
            st.write("该股票表现中性，建议暂时观望，等待更明确的投资信号。")
        else:
            st.error("### 🔴 不建议投资")
            st.write("基于当前分析，该股票存在较大风险，建议暂不投资或考虑减持。")
        
        # 投资风险提示
        st.warning("#### 风险提示")
        st.write("1. 本建议基于历史数据和模型预测，不构成投资保证")
        st.write("2. 股市存在风险，投资需谨慎")
        st.write("3. 请结合个人风险承受能力和投资目标做出决策")
        st.write("4. 建议关注宏观经济环境和行业政策变化")
        
    except Exception as e:
        st.error(f"生成投资建议时出错: {str(e)}")

def predict_financial_metrics(pe_data, erp_data, forecast_days=7):
    """
    预测PE和股权风险溢价
    
    :param pe_data: 包含PE数据的DataFrame
    :param erp_data: 包含股权风险溢价数据的DataFrame
    :param forecast_days: 预测天数
    :return: 预测结果字典和评估指标
    """
    try:
        # 合并PE和ERP数据
        merged_data = pd.merge(pe_data, erp_data, on='日期', how='inner')
        
        # 确保数据足够进行预测
        if len(merged_data) < 20:
            st.warning("数据量不足，无法进行有效预测")
            return None, None
        
        # 准备预测所需数据
        all_predictions = {}
        all_metrics = {}
        target_columns = ['市盈率(PE)', '股权风险溢价(ERP)']
        
        for target_col in target_columns:
            if target_col not in merged_data.columns:
                st.warning(f"缺少{target_col}数据，跳过预测")
                continue
                
            # 为目标变量创建特征
            df = merged_data[[target_col]].copy()
            
            # 添加滞后特征
            for i in range(1, 6):  # 使用5个滞后特征
                df[f'{target_col}_lag_{i}'] = df[target_col].shift(i)
                
            # 添加移动平均特征
            df[f'{target_col}_ma_5'] = df[target_col].rolling(window=5).mean()
            df[f'{target_col}_ma_10'] = df[target_col].rolling(window=10).mean()
            
            # 计算波动率
            df[f'{target_col}_volatility'] = df[target_col].pct_change().rolling(window=5).std()
            
            # 删除NaN值
            df = df.dropna()
            
            if len(df) < 10:
                st.warning(f"{target_col}特征数据量不足")
                continue
            
            # 准备特征和目标变量
            X = df.drop(columns=[target_col])
            y = df[target_col]
            
            # 数据归一化
            from sklearn.preprocessing import MinMaxScaler
            scaler = MinMaxScaler()
            X_scaled = scaler.fit_transform(X.values)
            
            # 划分训练集和测试集
            train_size = int(len(X_scaled) * 0.8)
            X_train, X_test = X_scaled[:train_size], X_scaled[train_size:]
            y_train, y_test = y[:train_size], y[train_size:]
            
            # 训练随机森林回归模型
            from sklearn.ensemble import RandomForestRegressor
            model = RandomForestRegressor(n_estimators=100, random_state=42)
            model.fit(X_train, y_train)
            
            # 测试模型性能
            y_pred = model.predict(X_test)
            from sklearn.metrics import mean_squared_error, r2_score
            mse = mean_squared_error(y_test, y_pred)
            rmse = np.sqrt(mse)
            r2 = r2_score(y_test, y_pred)
            
            all_metrics[target_col] = {
                'MSE': mse,
                'RMSE': rmse,
                'R2': r2,
                '样本数': len(y_test)
            }
            
            # 进行预测
            predictions = []
            last_features = X.iloc[-1:].values  # 取最后一行作为起始特征
            last_features_scaled = scaler.transform(last_features)
            
            for _ in range(forecast_days):
                # 预测下一个值
                next_pred = model.predict(last_features_scaled)[0]
                predictions.append(next_pred)
                
                # 更新特征用于下一次预测
                new_features = np.roll(last_features_scaled[0], -1)  # 左移一位
                new_features[-1] = next_pred  # 在最后位置添加新预测值
                last_features_scaled = new_features.reshape(1, -1)
            
            all_predictions[target_col] = predictions
            
        # 生成预测日期
        last_date = pd.to_datetime(merged_data['日期'].iloc[-1])
        forecast_dates = [(last_date + pd.Timedelta(days=i+1)).strftime('%Y-%m-%d') for i in range(forecast_days)]
        
        # 准备最终预测结果
        results = {
            '预测日期': forecast_dates,
            '预测结果': all_predictions,
            '评估指标': all_metrics
        }
        
        st.info(f"完成PE和ERP预测，预测{forecast_days}天")
        return results
    
    except Exception as e:
        st.error(f"预测财务指标失败: {str(e)}")
        return None


# 示例调用
if __name__ == "__main__":
    st.header("股票价格历史查询")
    # 初始化股票历史数据变量
    stock_history = None
    
    with st.form("stock_history"):
        stock_code = st.text_input("请输入股票代码", placeholder="例如: sh600519")
        start_date = st.date_input("输入起始日期", datetime.today(),max_value=datetime.today())
        end_date = st.date_input("输入终止日期", datetime.today(),min_value=start_date,max_value=datetime.today())
        submit_button= st.form_submit_button ("查询",use_container_width=True )
    
    if submit_button and stock_code:
        stock_history = get_stock_history(stock_code, start_date, end_date)
        st.success(f"成功获取 {stock_code} 的历史数据！共 {len(stock_history)} 条记录")
        stock_history.to_csv(CSV_PATH, index=False, encoding="utf-8-sig")
    elif submit_button:
        st.warning("请输入股票代码")
    elif CSV_PATH.exists():
        stock_history = pd.read_csv(CSV_PATH, encoding="utf-8-sig")
    
    # 确保有数据时才显示
    if stock_history is not None and not stock_history.empty:
        
        # 添加预测功能
        st.subheader("股票走势预测")
        days_to_predict = st.slider("选择预测未来天数", min_value=1, max_value=15, value=5)
        
        # 执行预测
        prediction_df, metrics = predict_stock_price(stock_history, days_to_predict)
        
        if prediction_df is not None:
            # 显示预测结果
            st.success(f"成功预测未来 {days_to_predict} 天的股票走势")
            
            # 显示模型评估指标
            with st.expander("查看模型评估指标"):
                st.write(f"均方误差 (MSE): {metrics['mse']:.2f}")
                st.write(f"均方根误差 (RMSE): {metrics['rmse']:.2f}")
                st.write(f"决定系数 (R²): {metrics['r2']:.4f}")
                st.write(f"训练样本数: {metrics['train_samples']}")
                st.write(f"测试样本数: {metrics['test_samples']}")
            
            # 显示预测结果表格
            st.dataframe(prediction_df, width='stretch')
            
            # 准备可视化数据
            # 添加历史数据的类型标识
            historical_data = stock_history.copy()
            historical_data['类型'] = '历史'
            historical_data['预测收盘价'] = historical_data['收盘价']
            
            # 合并历史数据和预测数据
            visualization_data = pd.concat([
                historical_data[['日期', '收盘价', '预测收盘价', '类型']].tail(60),  # 只显示最近60天的历史数据
                prediction_df[['日期', '预测收盘价', '类型']]
            ])
            
            # 创建预测图表
            st.subheader("历史价格与预测走势")
            
            # 基础图表设置
            prediction_base = alt.Chart(visualization_data, width=800, height=600)
            
            # 绘制历史价格线
            historical_line = prediction_base.mark_line(color='#1f77b4', strokeWidth=2).encode(
                x='日期:T',
                y=alt.Y('预测收盘价:Q', scale=alt.Scale(zero=False), title='价格'),
                tooltip=[alt.Tooltip('日期:T', format='%Y-%m-%d'), 
                         alt.Tooltip('预测收盘价:Q', format='.2f', title='价格'),
                         alt.Tooltip('类型:N')]
            ).transform_filter(
                alt.datum.类型 == '历史'
            )
            
            # 绘制预测价格线（虚线）
            prediction_line = prediction_base.mark_line(color='#ff7f0e', strokeDash=[5, 5], strokeWidth=2).encode(
                x='日期:T',
                y='预测收盘价:Q',
                tooltip=[alt.Tooltip('日期:T', format='%Y-%m-%d'), 
                         alt.Tooltip('预测收盘价:Q', format='.2f', title='预测价格'),
                         alt.Tooltip('类型:N')]
            ).transform_filter(
                alt.datum.类型 == '预测'
            )
            
            # 添加预测点
            prediction_points = prediction_base.mark_point(color='#ff7f0e', size=60).encode(
                x='日期:T',
                y='预测收盘价:Q',
                tooltip=[alt.Tooltip('日期:T', format='%Y-%m-%d'), 
                         alt.Tooltip('预测收盘价:Q', format='.2f', title='预测价格'),
                         alt.Tooltip('类型:N')]
            ).transform_filter(
                alt.datum.类型 == '预测'
            )
            
            # 添加分割线标识预测开始位置
            last_historical_date = historical_data['日期'].max()
            vertical_line = alt.Chart(pd.DataFrame({'x': [last_historical_date]})).mark_rule(
                color='gray',
                strokeDash=[5, 5],
                strokeWidth=1
            ).encode(x='x:T')
            
            # 添加图例说明
            legend_data = pd.DataFrame([
                {'category': '历史价格', 'color': '#1f77b4'},
                {'category': '预测价格', 'color': '#ff7f0e'}
            ])
            
            legend = alt.Chart(legend_data).mark_rect().encode(
                y=alt.Y('category:N', axis=alt.Axis(orient='right')),
                color=alt.Color('color:N', scale=None)
            )
            
            # 组合所有图层
            prediction_chart = alt.layer(
                historical_line,
                prediction_line,
                prediction_points,
                vertical_line
            ).configure_view(
                strokeWidth=0
            ).configure_axis(
                gridOpacity=0.3
            ).properties(
                title=f'{stock_code} 股票价格历史与未来预测走势',
                width='container',
                height=500
            ).interactive()
            
            st.altair_chart(prediction_chart, use_container_width=True)
            
            # 计算预测趋势
            last_historical_price = historical_data['收盘价'].iloc[-1]
            last_prediction_price = prediction_df['预测收盘价'].iloc[-1]
            price_change_percent = ((last_prediction_price - last_historical_price) / last_historical_price) * 100
            
            # 显示预测摘要
            st.info(f"预测摘要: 基于历史数据，预计未来 {days_to_predict} 天内，股价可能{'' if price_change_percent >= 0 else '下跌'} {abs(price_change_percent):.2f}%")
        else:
            st.error(metrics.get("error", "预测失败，请检查数据"))
            st.stop()
        
        # 添加PE和股权风险溢价分析
        st.subheader("财务指标分析")
        
        # 计算并显示市盈率
        pe_data = calculate_pe_ratio(stock_history, stock_code)
        if pe_data is not None and '市盈率(PE)' in pe_data.columns:
            st.write("### 市盈率(PE)分析")
            
            # 显示PE数据摘要
            latest_pe = pe_data['市盈率(PE)'].iloc[-1]
            avg_pe = pe_data['市盈率(PE)'].mean()
            st.metric("最新市盈率", f"{latest_pe:.2f}", f"{latest_pe - avg_pe:.2f}")
            
            # PE走势图
            pe_chart = alt.Chart(pe_data).mark_line(color='#2ca02c', strokeWidth=2).encode(
                x='日期:T',
                y=alt.Y('市盈率(PE):Q', scale=alt.Scale(zero=False), title='市盈率'),
                tooltip=[alt.Tooltip('日期:T', format='%Y-%m-%d'),
                         alt.Tooltip('市盈率(PE):Q', format='.2f')]
            ).properties(
                title=f'{stock_code} 市盈率走势图',
                width='container',
                height=400
            ).interactive()
            st.altair_chart(pe_chart, use_container_width=True)
        
        # 计算并显示股权风险溢价
        risk_free_rate = get_risk_free_rate()
        erp_data, avg_erp = calculate_equity_risk_premium(stock_history, risk_free_rate)
        if erp_data is not None and '股权风险溢价(ERP)' in erp_data.columns:
            st.write("### 股权风险溢价(ERP)分析")
            
            # 显示ERP数据摘要
            latest_erp = erp_data['股权风险溢价(ERP)'].iloc[-1]
            st.metric("最新股权风险溢价", f"{latest_erp:.4f}" if latest_erp is not None else "N/A", 
                      f"{latest_erp * 100:.2f}%" if latest_erp is not None else "N/A")
            
            # ERP走势图
            erp_chart = alt.Chart(erp_data).mark_line(color='#d62728', strokeWidth=2).encode(
                x='日期:T',
                y=alt.Y('股权风险溢价(ERP):Q', scale=alt.Scale(zero=False), title='股权风险溢价'),
                tooltip=[alt.Tooltip('日期:T', format='%Y-%m-%d'),
                         alt.Tooltip('股权风险溢价(ERP):Q', format='.4f'),
                         alt.Tooltip('风险评估:N')]
            ).properties(
                title=f'{stock_code} 股权风险溢价走势图',
                width='container',
                height=400
            ).interactive()
            st.altair_chart(erp_chart, use_container_width=True)
        
        # 执行PE和ERP预测
        if pe_data is not None and erp_data is not None:
            st.write("### 财务指标预测")
            forecast_days = st.slider("选择财务指标预测天数", min_value=1, max_value=10, value=5)
            financial_predictions = predict_financial_metrics(pe_data, erp_data, forecast_days)
            
            if financial_predictions is not None and '预测结果' in financial_predictions:
                # 显示预测结果
                st.write("#### 预测结果")
                
                # 准备预测数据可视化
                pred_dates = financial_predictions['预测日期']
                pred_results = financial_predictions['预测结果']
                
                # 创建预测结果DataFrame
                pred_df = pd.DataFrame({'日期': pred_dates})
                
                # 添加PE预测数据（如果有）
                if '市盈率(PE)' in pred_results:
                    pred_df['预测PE'] = pred_results['市盈率(PE)']
                    st.write("##### 市盈率预测")
                    
                    # PE预测图表
                    pe_pred_data = pd.DataFrame({
                        '日期': pred_dates,
                        '预测PE': pred_results['市盈率(PE)']
                    })
                    
                    pe_pred_chart = alt.Chart(pe_pred_data).mark_line(color='#2ca02c', strokeDash=[5, 5], strokeWidth=2).encode(
                        x='日期:T',
                        y=alt.Y('预测PE:Q', scale=alt.Scale(zero=False), title='预测市盈率'),
                        tooltip=[alt.Tooltip('日期:T', format='%Y-%m-%d'),
                                 alt.Tooltip('预测PE:Q', format='.2f')]
                    ).properties(
                        title=f'{stock_code} 市盈率预测走势',
                        width='container',
                        height=300
                    ).interactive()
                    st.altair_chart(pe_pred_chart, use_container_width=True)
                
                # 添加ERP预测数据（如果有）
                if '股权风险溢价(ERP)' in pred_results:
                    pred_df['预测ERP'] = pred_results['股权风险溢价(ERP)']
                    st.write("##### 股权风险溢价预测")
                    
                    # ERP预测图表
                    erp_pred_data = pd.DataFrame({
                        '日期': pred_dates,
                        '预测ERP': pred_results['股权风险溢价(ERP)']
                    })
                    
                    erp_pred_chart = alt.Chart(erp_pred_data).mark_line(color='#d62728', strokeDash=[5, 5], strokeWidth=2).encode(
                        x='日期:T',
                        y=alt.Y('预测ERP:Q', scale=alt.Scale(zero=False), title='预测股权风险溢价'),
                        tooltip=[alt.Tooltip('日期:T', format='%Y-%m-%d'),
                                 alt.Tooltip('预测ERP:Q', format='.4f')]
                    ).properties(
                        title=f'{stock_code} 股权风险溢价预测走势',
                        width='container',
                        height=300
                    ).interactive()
                    st.altair_chart(erp_pred_chart, use_container_width=True)
                
                # 显示预测数据表格
                st.dataframe(pred_df, width='stretch')
                
                # 显示模型评估指标
                if '评估指标' in financial_predictions:
                    with st.expander("查看财务指标预测模型评估"):
                        for metric_name, metric_values in financial_predictions['评估指标'].items():
                            st.write(f"**{metric_name} 模型评估:**")
                            st.write(f"  均方误差 (MSE): {metric_values['MSE']:.4f}")
                            st.write(f"  均方根误差 (RMSE): {metric_values['RMSE']:.4f}")
                            st.write(f"  决定系数 (R²): {metric_values['R2']:.4f}")
                            st.write(f"  测试样本数: {metric_values['样本数']}")
        
        # 调用投资建议分析函数
        show_investment_advice(stock_code, pe_data, erp_data, price_change_percent, historical_data)
        
        # 原有的历史数据可视化保持不变
        st.subheader("历史数据可视化")
        
        # 设置Altair图表的默认设置，确保显示所有数据点
        alt.data_transformers.disable_max_rows()
        
        # 创建基础图表
        base = alt.Chart(stock_history, width=800, height=600)
        
        # 创建选择器用于交互
        nearest = alt.selection(type='single', nearest=True, on='mouseover',
                                fields=['日期'], empty='none')
        
        choices=st.multiselect("请选择要显示的指标", ['开盘价', '收盘价', '最高价', '最低价'], 
            default=['开盘价', '收盘价', '最高价', '最低价'])
        
        # 绘制多条线
        lines = base.mark_line().encode(
            x='日期:T',
            y=alt.Y('value:Q', scale=alt.Scale(zero=False)),
            color='variable:N',
            strokeWidth=alt.value(2)
        ).transform_fold(
            choices,
            as_=['variable', 'value']
        )
        
        # 添加点和工具提示
        points = lines.mark_point().encode(
            opacity=alt.value(0)
        ).add_params(
            nearest
        )
        
        # 添加垂直线和交互式工具提示
        rule = base.mark_rule(color='gray').encode(
            x='日期:T',
        ).transform_filter(
            nearest
        )
        
        # 添加详细的工具提示
        tooltip = alt.Chart(stock_history).mark_text(align='left', dx=5, dy=-5).encode(
            x='日期:T',
            y='value:Q',
            text=alt.Text('value:Q', format='.2f'),
            opacity=alt.condition(nearest, alt.value(1), alt.value(0)),
            color='variable:N'
        ).transform_fold(
            ['开盘价', '收盘价', '最高价', '最低价'],
            as_=['variable', 'value']
        ).add_params(
            nearest
        )
        
        # 组合所有图层
        chart = alt.layer(
            lines,
            points,
            rule,
            tooltip
        ).configure_view(
            strokeWidth=0
        ).configure_axis(
            gridOpacity=0.3
        ).properties(
            title=f'{stock_code} 股票价格历史走势图'
        ).interactive()
        
        st.altair_chart(chart, width='stretch')
        
        if st.checkbox("显示表格数据"):
            st.dataframe(stock_history, width='stretch')


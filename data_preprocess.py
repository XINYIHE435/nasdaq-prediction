"""
数据预处理模块
负责加载、清洗和处理纳斯达克指数、VIX和EPU数据
"""

import pandas as pd
import numpy as np
from statsmodels.tsa.stattools import adfuller
from datetime import datetime


def load_nasdaq_data(file_path):
    """
    加载纳斯达克数据

    Args:
        file_path: CSV文件路径

    Returns:
        处理后的DataFrame，包含日期和收盘价
    """
    df = pd.read_csv(file_path)

    # 处理列名（可能是中文）
    df.columns = df.columns.str.strip()

    # 识别日期和收盘价列
    date_col = '日期' if '日期' in df.columns else 'date'
    close_col = '收盘' if '收盘' in df.columns else 'close'

    # 选择需要的列
    df = df[[date_col, close_col]].copy()
    df.columns = ['date', 'close']

    # 转换日期格式
    df['date'] = pd.to_datetime(df['date'])

    # 处理收盘价（移除逗号和引号）
    if df['close'].dtype == 'object':
        df['close'] = df['close'].str.replace(',', '').str.replace('"', '')
    df['close'] = pd.to_numeric(df['close'], errors='coerce')

    # 按日期排序
    df = df.sort_values('date').reset_index(drop=True)

    # 删除缺失值
    df = df.dropna()

    return df


def load_vix_data(file_path):
    """
    加载VIX数据

    Args:
        file_path: CSV文件路径

    Returns:
        处理后的DataFrame
    """
    df = pd.read_csv(file_path)
    df.columns = df.columns.str.strip()

    # 选择日期和收盘价
    df = df[['date', 'close']].copy()
    df.columns = ['date', 'vix']

    # 转换日期格式
    df['date'] = pd.to_datetime(df['date'])

    # 转换为数值
    df['vix'] = pd.to_numeric(df['vix'], errors='coerce')

    # 排序并删除缺失值
    df = df.sort_values('date').reset_index(drop=True)
    df = df.dropna()

    return df


def load_epu_data(file_path):
    """
    加载EPU数据（经济政策不确定性指数）

    Args:
        file_path: XLSX文件路径

    Returns:
        处理后的DataFrame
    """
    # 读取Excel文件
    df = pd.read_excel(file_path)

    # 清理列名
    df.columns = [str(col).strip() for col in df.columns]

    # 检查是否有Year和Month列
    if 'Year' in df.columns and 'Month' in df.columns:
        # 过滤掉非数值行（如描述性文字）
        df = df[pd.to_numeric(df['Year'], errors='coerce').notna()]
        df = df[pd.to_numeric(df['Month'], errors='coerce').notna()]
        # 使用Year和Month构建日期（每月第一天）
        df['date'] = pd.to_datetime(
            df['Year'].astype(int).astype(str) + '-' +
            df['Month'].astype(int).astype(str) + '-01'
        )

        # 找到EPU值列
        value_cols = [col for col in df.columns if 'uncert' in col.lower() or 'index' in col.lower()]
        if value_cols:
            value_col = value_cols[0]
        else:
            # 假设包含数值的最后一列
            value_col = df.select_dtypes(include=[np.number]).columns[-1]

        df = df[['date', value_col]].copy()
        df.columns = ['date', 'epu']
    else:
        # 尝试找到日期列和EPU值列
        date_cols = [col for col in df.columns if 'date' in col.lower() or '日期' in col]
        value_cols = [col for col in df.columns if 'epu' in col.lower() or 'index' in col.lower()]

        if not date_cols:
            date_col = df.columns[0]
        else:
            date_col = date_cols[0]

        if not value_cols:
            value_col = df.columns[1]
        else:
            value_col = value_cols[0]

        df = df[[date_col, value_col]].copy()
        df.columns = ['date', 'epu']
        df['date'] = pd.to_datetime(df['date'], errors='coerce')

    # 转换为数值
    df['epu'] = pd.to_numeric(df['epu'], errors='coerce')

    # 删除缺失值
    df = df.dropna()

    # 按照yearmonth去重（如果存在重复）
    df = df.drop_duplicates(subset=['date'], keep='first')

    # 排序
    df = df.sort_values('date').reset_index(drop=True)

    return df


def resample_to_weekly(df, date_col='date', value_col='close', agg='last'):
    """
    将数据重采样为周度数据

    Args:
        df: DataFrame
        date_col: 日期列名
        value_col: 数值列名
        agg: 聚合方式，'last'表示取每周最后一个值

    Returns:
        周度数据DataFrame
    """
    df_copy = df.copy()
    df_copy = df_copy.set_index(date_col)

    # 重采样为周度（周五）
    if agg == 'last':
        df_weekly = df_copy.resample('W-FRI').last()
    else:
        df_weekly = df_copy.resample('W-FRI').mean()

    df_weekly = df_weekly.reset_index()
    df_weekly = df_weekly.dropna()

    return df_weekly


def interpolate_epu_to_weekly(epu_df, start_date, end_date):
    """
    将月度EPU数据插值为周度数据

    Args:
        epu_df: EPU月度数据
        start_date: 起始日期
        end_date: 结束日期

    Returns:
        周度EPU数据
    """
    # 创建周度日期范围
    weekly_dates = pd.date_range(start=start_date, end=end_date, freq='W-FRI')
    weekly_df = pd.DataFrame({'date': weekly_dates})

    # 合并EPU数据
    epu_df_copy = epu_df.copy()

    # 删除重复的日期（保留第一个）
    epu_df_copy = epu_df_copy.drop_duplicates(subset=['date'], keep='first')

    epu_df_copy = epu_df_copy.set_index('date')

    # 重采样到周度并线性插值
    epu_weekly = epu_df_copy.resample('W-FRI').asfreq()
    epu_weekly = epu_weekly.interpolate(method='linear')
    epu_weekly = epu_weekly.reset_index()

    return epu_weekly


def calculate_log_returns(df, price_col='close'):
    """
    计算对数收益率

    Args:
        df: DataFrame
        price_col: 价格列名

    Returns:
        添加了收益率列的DataFrame
    """
    df_copy = df.copy()
    df_copy['log_return'] = np.log(df_copy[price_col]) - np.log(df_copy[price_col].shift(1))
    return df_copy


def adf_test(series, name='Series'):
    """
    执行ADF单位根检验

    Args:
        series: 时间序列
        name: 序列名称

    Returns:
        检验结果字典
    """
    result = adfuller(series.dropna(), autolag='AIC')

    output = {
        'name': name,
        'adf_statistic': result[0],
        'p_value': result[1],
        'n_lags': result[2],
        'n_obs': result[3],
        'critical_values': result[4],
        'is_stationary': result[1] < 0.05
    }

    return output


def create_election_dummy(df, weeks_before=26):
    """
    创建选举事件虚拟变量
    美国中期选举每4年一次，11月举行
    标记选举前6个月（26周）为1

    中期选举年份: 2022, 2018, 2014, 2010, 2006, 2002, 1998

    Args:
        df: DataFrame（必须包含'date'列）
        weeks_before: 选举前的周数（默认26周，约6个月）

    Returns:
        添加了election_dummy列的DataFrame
    """
    df_copy = df.copy()

    # 中期选举日期（11月第一个星期二）
    election_dates = [
        '2022-11-08',
        '2018-11-06',
        '2014-11-04',
        '2010-11-02',
        '2006-11-07',
        '2002-11-05',
        '1998-11-03'
    ]

    # 初始化虚拟变量为0
    df_copy['election_dummy'] = 0

    # 对每个选举日期，标记前26周为1
    for election_date in election_dates:
        election_dt = pd.to_datetime(election_date)
        # 计算选举前26周的起始日期
        start_dt = election_dt - pd.Timedelta(weeks=weeks_before)

        # 标记这段时间内的数据
        mask = (df_copy['date'] >= start_dt) & (df_copy['date'] <= election_dt)
        df_copy.loc[mask, 'election_dummy'] = 1

    return df_copy


def merge_all_data(nasdaq_df, vix_df, epu_df):
    """
    合并所有数据集

    Args:
        nasdaq_df: 纳斯达克周度数据
        vix_df: VIX周度数据
        epu_df: EPU周度数据

    Returns:
        合并后的DataFrame
    """
    # 以纳斯达克数据为基准
    merged = nasdaq_df.copy()

    # 合并VIX数据
    merged = pd.merge(merged, vix_df, on='date', how='left')

    # 合并EPU数据
    merged = pd.merge(merged, epu_df, on='date', how='left')

    # 填充缺失值（使用前向填充）
    merged = merged.ffill().bfill()

    return merged


def prepare_modeling_data(nasdaq_file, vix_file, epu_file,
                          start_date='2008-01-01'):
    """
    完整的数据准备流程

    Args:
        nasdaq_file: 纳斯达克数据文件路径
        vix_file: VIX数据文件路径
        epu_file: EPU数据文件路径
        start_date: 起始日期

    Returns:
        准备好的建模数据DataFrame和诊断信息
    """
    print("=" * 60)
    print("数据预处理流程开始")
    print("=" * 60)

    # 1. 加载数据
    print("\n[1/7] 加载数据...")
    nasdaq_df = load_nasdaq_data(nasdaq_file)
    vix_df = load_vix_data(vix_file)
    epu_df = load_epu_data(epu_file)
    print(f"  - 纳斯达克数据: {len(nasdaq_df)} 条记录")
    print(f"  - VIX数据: {len(vix_df)} 条记录")
    print(f"  - EPU数据: {len(epu_df)} 条记录")

    # 2. 重采样为周度数据
    print("\n[2/7] 重采样为周度数据...")
    nasdaq_weekly = resample_to_weekly(nasdaq_df, value_col='close')
    vix_weekly = resample_to_weekly(vix_df, value_col='vix')
    print(f"  - 纳斯达克周度数据: {len(nasdaq_weekly)} 周")
    print(f"  - VIX周度数据: {len(vix_weekly)} 周")

    # 3. EPU插值为周度
    print("\n[3/7] EPU数据插值为周度...")
    # 确定日期范围
    start = pd.to_datetime(start_date)
    end = nasdaq_weekly['date'].max()
    epu_weekly = interpolate_epu_to_weekly(epu_df, start, end)
    print(f"  - EPU周度数据: {len(epu_weekly)} 周")

    # 4. 合并数据
    print("\n[4/7] 合并所有数据...")
    merged_df = merge_all_data(nasdaq_weekly, vix_weekly, epu_weekly)

    # 筛选日期范围
    merged_df = merged_df[merged_df['date'] >= start]
    print(f"  - 合并后数据: {len(merged_df)} 周")

    # 5. 计算对数收益率
    print("\n[5/7] 计算对数收益率...")
    merged_df = calculate_log_returns(merged_df, price_col='close')

    # 6. 创建选举虚拟变量
    print("\n[6/7] 创建选举虚拟变量...")
    merged_df = create_election_dummy(merged_df, weeks_before=26)
    election_weeks = merged_df['election_dummy'].sum()
    print(f"  - 历史中期选举前26周共有 {election_weeks} 周被标记")

    # 7. 单位根检验
    print("\n[7/7] 执行单位根检验...")
    diagnostics = {}

    # 对收益率进行ADF检验
    returns_test = adf_test(merged_df['log_return'], name='对数收益率')
    print(f"\n  对数收益率 ADF检验:")
    print(f"    - ADF统计量: {returns_test['adf_statistic']:.4f}")
    print(f"    - p值: {returns_test['p_value']:.4f}")
    print(f"    - 平稳性: {'是' if returns_test['is_stationary'] else '否'}")
    diagnostics['returns_adf'] = returns_test

    # 删除第一行（收益率为NaN）
    merged_df = merged_df.dropna(subset=['log_return'])

    print("\n" + "=" * 60)
    print(f"数据预处理完成！最终数据集包含 {len(merged_df)} 周的数据")
    print(f"日期范围: {merged_df['date'].min().date()} 至 {merged_df['date'].max().date()}")
    print("=" * 60 + "\n")

    return merged_df, diagnostics


if __name__ == "__main__":
    # 测试数据预处理
    df, diag = prepare_modeling_data(
        'nasdaq_composite.csv',
        'VIX_history.csv',
        'EPU_history.xlsx'
    )

    print("\n数据集前5行:")
    print(df.head())

    print("\n数据集统计信息:")
    print(df.describe())

"""
选举年vs非选举年VIX分析模块
绘制中期选举年与非选举年VIX指数月度走势对比
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
from datetime import datetime


def load_and_prepare_vix_data(vix_file='VIX_history.csv'):
    """
    加载VIX数据并准备分析

    Args:
        vix_file: VIX数据文件路径

    Returns:
        处理后的VIX DataFrame
    """
    df = pd.read_csv(vix_file)
    df.columns = df.columns.str.strip()

    # 选择日期和收盘价
    df = df[['date', 'close']].copy()
    df.columns = ['date', 'vix']

    # 转换日期格式
    df['date'] = pd.to_datetime(df['date'])

    # 转换为数值
    df['vix'] = pd.to_numeric(df['vix'], errors='coerce')

    # 删除缺失值
    df = df.dropna()

    # 提取年份和月份
    df['year'] = df['date'].dt.year
    df['month'] = df['date'].dt.month

    return df


def identify_election_years(start_year=1970, end_year=2025):
    """
    识别中期选举年份

    中期选举每4年一次，在偶数年举行，但不是总统选举年
    总统选举年: 2024, 2020, 2016, 2012, 2008, 2004, 2000...
    中期选举年: 2022, 2018, 2014, 2010, 2006, 2002, 1998...

    Args:
        start_year: 起始年份
        end_year: 结束年份

    Returns:
        中期选举年份列表
    """
    election_years = []

    for year in range(start_year, end_year + 1):
        # 偶数年
        if year % 2 == 0:
            # 不是总统选举年（总统选举年能被4整除）
            if year % 4 != 0:
                election_years.append(year)

    return election_years


def calculate_monthly_vix_stats(df, election_years):
    """
    计算选举年和非选举年的月度VIX统计

    Args:
        df: VIX数据DataFrame
        election_years: 中期选举年份列表

    Returns:
        选举年和非选举年的月度统计
    """
    # 标记选举年
    df['is_election_year'] = df['year'].isin(election_years)

    # 对于选举年，只统计5-10月的数据
    df['election_period'] = df.apply(
        lambda row: row['is_election_year'] and (5 <= row['month'] <= 10),
        axis=1
    )

    # 选举年：仅统计5-10月
    election_vix = df[df['election_period']].groupby('month')['vix'].median()

    # 非选举年：统计所有月份
    non_election_vix = df[~df['is_election_year']].groupby('month')['vix'].median()

    return election_vix, non_election_vix


def plot_election_vs_non_election_vix(vix_file='VIX_history.csv',
                                       save_path='output/07_election_vix_comparison.png'):
    """
    绘制中期选举年vs非选举年VIX月度对比图

    Args:
        vix_file: VIX数据文件路径
        save_path: 保存路径
    """
    matplotlib.rcParams['font.sans-serif'] = ['SimHei']
    matplotlib.rcParams['axes.unicode_minus'] = False

    print("\n绘制选举年vs非选举年VIX对比图...")

    # 加载数据
    df = load_and_prepare_vix_data(vix_file)

    # 识别选举年
    election_years = identify_election_years(start_year=1970, end_year=2025)
    print(f"  识别到的中期选举年份: {election_years}")

    # 计算月度统计
    election_vix, non_election_vix = calculate_monthly_vix_stats(df, election_years)

    # 绘图
    fig, ax = plt.subplots(figsize=(12, 6))

    # 非选举年（全年）
    months = range(1, 13)
    ax.plot(months, [non_election_vix.get(m, np.nan) for m in months],
            color='red', linewidth=2.5, marker='o', markersize=8,
            label='非选举年（全年）', alpha=0.8)

    # 选举年（5-10月）
    election_months = range(5, 11)
    election_values = [election_vix.get(m, np.nan) for m in election_months]
    ax.plot(election_months, election_values,
            color='blue', linewidth=2.5, marker='s', markersize=8,
            label='中期选举年（5-10月）', alpha=0.8)

    # 标注选举月（11月）
    ax.axvline(x=11, color='green', linestyle='--', linewidth=2, alpha=0.5,
               label='中期选举月（11月）')

    ax.set_title('中期选举年vs非选举年VIX指数月度走势对比（1970-2025）',
                 fontsize=16, fontweight='bold')
    ax.set_xlabel('月份', fontsize=12)
    ax.set_ylabel('VIX指数中位数', fontsize=12)
    ax.set_xticks(range(1, 13))
    ax.set_xticklabels(['1月', '2月', '3月', '4月', '5月', '6月',
                        '7月', '8月', '9月', '10月', '11月', '12月'])
    ax.legend(loc='best', fontsize=11)
    ax.grid(True, alpha=0.3)

    # 添加说明文字
    note_text = (
        f"说明:\n"
        f"· 中期选举年份（蓝色）: {len(election_years)}次，包括{election_years[-3:]}\n"
        f"· 非选举年（红色）: 其他所有年份\n"
        f"· 数据来源: VIX历史数据（1970-2025）"
    )
    ax.text(0.02, 0.98, note_text, transform=ax.transAxes,
            fontsize=9, verticalalignment='top',
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.3))

    plt.tight_layout()
    try:
        plt.savefig(save_path, bbox_inches='tight')
        print(f"  图表已保存: {save_path}")
    except Exception as e:
        print(f"  无法保存图表 {save_path}: {e}")
    finally:
        plt.close(fig)

    # 输出统计结果
    print(f"\n统计结果:")
    print(f"  选举年5-10月VIX中位数均值: {election_vix.mean():.2f}")
    print(f"  非选举年全年VIX中位数均值: {non_election_vix.mean():.2f}")

    return election_vix, non_election_vix


if __name__ == "__main__":
    plot_election_vs_non_election_vix()

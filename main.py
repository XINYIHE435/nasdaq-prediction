"""
主程序
整合所有模块，执行完整的建模流程并生成输出
"""
import matplotlib
matplotlib.use('Agg')
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
import warnings
from matplotlib import font_manager
import os

def _ensure_output_dir(path='output'):
    """确保输出目录存在，无法创建时打印错误信息。"""
    try:
        os.makedirs(path, exist_ok=True)
    except Exception as e:
        print(f"  无法创建输出目录 {path}: {e}")

# 导入自定义模块
from data_preprocess import prepare_modeling_data
from arimax_model import build_arimax_model, interpret_election_effect
from garch_model import build_garch_models, compare_garch_models
from scenario_simulation import (
    run_scenario_analysis,
    create_summary_table,
    estimate_base_parameters,
    calculate_percentile_paths
)
from election_vix_analysis import plot_election_vs_non_election_vix

warnings.filterwarnings('ignore')

# 设置图表风格
sns.set_style("whitegrid")
plt.rcParams['figure.dpi'] = 100
plt.rcParams['savefig.dpi'] = 300


def plot_historical_data(df, save_path='output/01_historical_data.png'):
    """
    绘制历史数据图

    Args:
        df: 数据DataFrame
        save_path: 保存路径
    """
    matplotlib.rcParams['font.sans-serif'] = ['SimHei']
    matplotlib.rcParams['axes.unicode_minus'] = False
    fig, axes = plt.subplots(3, 1, figsize=(14, 10))

    # 纳斯达克指数
    axes[0].plot(df['date'], df['close'], color='blue', linewidth=1)
    axes[0].set_title('纳斯达克综合指数历史走势', fontsize=14, fontweight='bold')
    axes[0].set_ylabel('指数点位', fontsize=12)
    axes[0].grid(True, alpha=0.3)

    # VIX指数
    axes[1].plot(df['date'], df['vix'], color='red', linewidth=1)
    axes[1].set_title('VIX恐慌指数', fontsize=14, fontweight='bold')
    axes[1].set_ylabel('VIX', fontsize=12)
    axes[1].grid(True, alpha=0.3)

    # EPU指数
    axes[2].plot(df['date'], df['epu'], color='green', linewidth=1)
    axes[2].set_title('经济政策不确定性指数 (EPU)', fontsize=14, fontweight='bold')
    axes[2].set_ylabel('EPU', fontsize=12)
    axes[2].set_xlabel('日期', fontsize=12)
    axes[2].grid(True, alpha=0.3)

    plt.tight_layout()
    try:
        plt.savefig(save_path, bbox_inches='tight')
        print(f"  图表已保存: {save_path}")
    except Exception as e:
        print(f"  无法保存图表 {save_path}: {e}")
    finally:
        plt.close(fig)


def plot_returns_and_volatility(df, garch_results, save_path='output/02_returns_volatility.png'):
    """
    绘制收益率和条件波动率

    Args:
        df: 数据DataFrame
        garch_results: GARCH建模结果
        save_path: 保存路径
    """
    matplotlib.rcParams['font.sans-serif'] = ['SimHei']
    matplotlib.rcParams['axes.unicode_minus'] = False
    fig, axes = plt.subplots(2, 1, figsize=(14, 8))

    # 收益率
    axes[0].plot(df['date'], df['log_return'], color='blue', linewidth=0.8, alpha=0.7)
    axes[0].axhline(y=0, color='red', linestyle='--', linewidth=1)
    axes[0].set_title('纳斯达克对数收益率', fontsize=14, fontweight='bold')
    axes[0].set_ylabel('对数收益率', fontsize=12)
    axes[0].grid(True, alpha=0.3)

    # 条件波动率
    cond_vol = garch_results['garch_diagnostics']['conditional_volatility']
    dates = df['date'].iloc[:len(cond_vol)]
    axes[1].plot(dates, cond_vol, color='red', linewidth=1)
    axes[1].set_title('条件波动率 (GARCH模型)', fontsize=14, fontweight='bold')
    axes[1].set_ylabel('波动率 (%)', fontsize=12)
    axes[1].set_xlabel('日期', fontsize=12)
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    try:
        plt.savefig(save_path, bbox_inches='tight')
        print(f"  图表已保存: {save_path}")
    except Exception as e:
        print(f"  无法保存图表 {save_path}: {e}")
    finally:
        plt.close(fig)


def plot_forecast_paths(df, scenario_results, n_weeks=35,
                        save_path='output/03_forecast_paths.png'):
    """
    绘制三种情景的预测路径

    Args:
        df: 历史数据DataFrame
        scenario_results: 情景分析结果
        n_weeks: 预测周数
        save_path: 保存路径
    """
    matplotlib.rcParams['font.sans-serif'] = ['SimHei']
    matplotlib.rcParams['axes.unicode_minus'] = False
    fig, ax = plt.subplots(figsize=(14, 8))

    # 绘制历史数据（最近52周）
    recent_data = df.tail(52).copy()
    recent_data = recent_data.dropna(subset=['date', 'close'])  # 确保没有NaT
    ax.plot(recent_data['date'], recent_data['close'],
            color='black', linewidth=2, label='历史数据')

    # 生成未来日期
    last_date = df['date'].max()
    future_dates = pd.date_range(start=last_date, periods=n_weeks + 1, freq='W-FRI')[1:]

    # 颜色映射
    colors = {
        'baseline': 'blue',
        'optimistic': 'green',
        'pessimistic': 'red'
    }

    scenario_names = {
        'baseline': '基准情景',
        'optimistic': '乐观情景',
        'pessimistic': '悲观情景'
    }

    # 绘制每个情景
    for scenario_key in ['baseline', 'optimistic', 'pessimistic']:
        result = scenario_results[scenario_key]
        paths = result['paths']

        # 计算分位数路径
        percentile_df = calculate_percentile_paths(paths)
        mean_path = percentile_df['mean'].values
        p5_path = percentile_df['p5'].values
        p95_path = percentile_df['p95'].values

        color = colors[scenario_key]
        name = scenario_names[scenario_key]

        # 绘制均值路径
        full_dates = pd.to_datetime(np.concatenate([[last_date], future_dates]))
        ax.plot(full_dates, mean_path, color=color, linewidth=2.5,
                label=f'{name} (均值)', linestyle='-')

        # 绘制95%置信区间
        ax.fill_between(full_dates, p5_path, p95_path,
                        color=color, alpha=0.2, label=f'{name} (95%置信区间)')

    ax.set_title('纳斯达克指数未来8个月走势预测（三种情景）',
                 fontsize=16, fontweight='bold')
    ax.set_xlabel('日期', fontsize=12)
    ax.set_ylabel('指数点位', fontsize=12)
    ax.legend(loc='best', fontsize=10)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    try:
        plt.savefig(save_path, bbox_inches='tight')
        print(f"  图表已保存: {save_path}")
    except Exception as e:
        print(f"  无法保存图表 {save_path}: {e}")
    finally:
        plt.close(fig)


def plot_volatility_forecast(garch_results, horizon=35, save_path='output/04_volatility_forecast.png'):
    """
    绘制波动率预测图

    Args:
        garch_results: GARCH建模结果
        horizon: 预测期数
        save_path: 保存路径
    """
    matplotlib.rcParams['font.sans-serif'] = ['SimHei']
    matplotlib.rcParams['axes.unicode_minus'] = False
    fig, ax = plt.subplots(figsize=(12, 6))

    garch_forecast = garch_results['garch_forecast']

    # 绘制GARCH预测
    ax.plot(garch_forecast['horizon'], garch_forecast['volatility'] * 100,
            marker='o', linewidth=2, markersize=8, label='GARCH(1,1) 预测',
            color='blue')

    # 如果有GARCH-X预测也绘制
    if 'garchx_forecast' in garch_results:
        garchx_forecast = garch_results['garchx_forecast']
        ax.plot(garchx_forecast['horizon'], garchx_forecast['volatility'] * 100,
                marker='s', linewidth=2, markersize=8, label='GARCH-X 预测',
                color='red', linestyle='--')

    ax.set_title(f'未来{horizon}周波动率预测', fontsize=16, fontweight='bold')
    ax.set_xlabel('预测周数', fontsize=12)
    ax.set_ylabel('波动率 (%)', fontsize=12)
    ax.legend(loc='best', fontsize=11)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    try:
        plt.savefig(save_path, bbox_inches='tight')
        print(f"  图表已保存: {save_path}")
    except Exception as e:
        print(f"  无法保存图表 {save_path}: {e}")
    finally:
        plt.close(fig)


def plot_final_distribution(scenario_results, n_weeks=35, save_path='output/05_final_distribution.png'):
    """
    绘制最终价格分布图

    Args:
        scenario_results: 情景分析结果
        n_weeks: 预测周数
        save_path: 保存路径
    """
    matplotlib.rcParams['font.sans-serif'] = ['SimHei']
    matplotlib.rcParams['axes.unicode_minus'] = False
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))

    scenario_keys = ['baseline', 'optimistic', 'pessimistic']
    scenario_names = ['基准情景', '乐观情景', '悲观情景']
    colors = ['blue', 'green', 'red']

    for idx, (key, name, color) in enumerate(zip(scenario_keys, scenario_names, colors)):
        result = scenario_results[key]
        final_prices = result['paths'][:, -1]
        stats = result['statistics']

        ax = axes[idx]

        # 绘制直方图
        ax.hist(final_prices, bins=50, color=color, alpha=0.6, edgecolor='black')

        # 绘制均值和置信区间
        ax.axvline(stats['mean_final_price'], color='black', linestyle='--',
                   linewidth=2, label=f"均值: {stats['mean_final_price']:.0f}")
        ax.axvline(stats['ci_lower'], color='orange', linestyle=':',
                   linewidth=2, label=f"95% CI下限: {stats['ci_lower']:.0f}")
        ax.axvline(stats['ci_upper'], color='orange', linestyle=':',
                   linewidth=2, label=f"95% CI上限: {stats['ci_upper']:.0f}")

        ax.set_title(name, fontsize=14, fontweight='bold')
        ax.set_xlabel('最终指数点位', fontsize=11)
        ax.set_ylabel('频数', fontsize=11)
        ax.legend(fontsize=9)
        ax.grid(True, alpha=0.3)

    plt.suptitle(f'{n_weeks}周后纳斯达克指数分布（三种情景）', fontsize=16, fontweight='bold', y=1.02)
    plt.tight_layout()
    try:
        plt.savefig(save_path, bbox_inches='tight')
        print(f"  图表已保存: {save_path}")
    except Exception as e:
        print(f"  无法保存图表 {save_path}: {e}")
    finally:
        plt.close(fig)


def plot_arimax_forecast_with_history(df, arimax_forecast, save_path='output/06_arimax_index_forecast.png'):
    """
    绘制ARIMAX预测指数走势（历史+预测）

    Args:
        df: 历史数据DataFrame
        arimax_forecast: ARIMAX收益率预测DataFrame
        save_path: 保存路径
    """
    matplotlib.rcParams['font.sans-serif'] = ['SimHei']
    matplotlib.rcParams['axes.unicode_minus'] = False
    fig, ax = plt.subplots(figsize=(14, 7))

    # 将收益率转换为指数点位
    last_price = df['close'].iloc[-1]
    last_date = df['date'].max()

    # 计算预测的指数点位
    forecast_prices = [last_price]
    for ret in arimax_forecast['forecast_return'].values:
        # 使用对数收益率公式: P_t = P_{t-1} * exp(r_t)
        next_price = forecast_prices[-1] * np.exp(ret)
        forecast_prices.append(next_price)

    # 构建完整的预测序列（包含最后一个历史点位）
    forecast_dates = pd.to_datetime(np.concatenate([[last_date], arimax_forecast['date'].values]))
    forecast_prices = np.array(forecast_prices)

    # 绘制历史数据（最近104周，约2年）
    recent_data = df.tail(104)
    ax.plot(recent_data['date'], recent_data['close'],
            color='blue', linewidth=2, label='历史数据', alpha=0.8)

    # 绘制ARIMAX预测
    ax.plot(forecast_dates, forecast_prices,
            color='red', linewidth=2.5, linestyle='--',
            marker='o', markersize=4, label='ARIMAX预测', alpha=0.9)

    # 标注当前点位
    ax.scatter([last_date], [last_price], color='green', s=100, zorder=5,
               label=f'当前点位: {last_price:.2f}')

    # 标注最终预测点位
    final_price = forecast_prices[-1]
    final_date = forecast_dates[-1]
    ax.scatter([final_date], [final_price], color='orange', s=100, zorder=5,
               label=f'预测点位: {final_price:.2f}')

    ax.set_title('ARIMAX模型预测：纳斯达克指数未来35周走势', fontsize=16, fontweight='bold')
    ax.set_xlabel('日期', fontsize=12)
    ax.set_ylabel('指数点位', fontsize=12)
    ax.legend(loc='best', fontsize=11)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    try:
        plt.savefig(save_path, bbox_inches='tight')
        print(f"  图表已保存: {save_path}")
    except Exception as e:
        print(f"  无法保存图表 {save_path}: {e}")
    finally:
        plt.close(fig)


def save_results_to_csv(scenario_results, arimax_forecast, garch_results,
                        output_dir='output'):
    """
    保存预测结果到CSV文件

    Args:
        scenario_results: 情景分析结果
        arimax_forecast: ARIMAX收益率预测
        garch_results: GARCH波动率预测
        output_dir: 输出目录
    """
    # 1. 情景分析汇总表
    summary_df = create_summary_table(scenario_results)
    summary_df.to_csv(f'{output_dir}/scenario_summary.csv', index=False, encoding='utf-8-sig')
    print(f"  表格已保存: {output_dir}/scenario_summary.csv")

    # 2. ARIMAX收益率预测
    arimax_forecast.to_csv(f'{output_dir}/arimax_forecast.csv', index=False, encoding='utf-8-sig')
    print(f"  表格已保存: {output_dir}/arimax_forecast.csv")

    # 3. GARCH波动率预测
    garch_results['garch_forecast'].to_csv(f'{output_dir}/garch_forecast.csv',
                                           index=False, encoding='utf-8-sig')
    print(f"  表格已保存: {output_dir}/garch_forecast.csv")


def generate_model_report(df, arimax_model, garch_results, scenario_results,
                         output_file='output/model_report.txt'):
    """
    生成模型说明报告

    Args:
        df: 数据DataFrame
        arimax_model: ARIMAX模型
        garch_results: GARCH建模结果
        scenario_results: 情景分析结果
        output_file: 输出文件路径
    """
    with open(output_file, 'w', encoding='utf-8') as f:
        f.write("=" * 80 + "\n")
        f.write("纳斯达克指数预判模型说明文档\n")
        f.write("=" * 80 + "\n\n")

        # 1. 模型概述
        f.write("一、模型概述\n")
        f.write("-" * 80 + "\n")
        f.write("本模型旨在预测美国中期选举前纳斯达克指数的未来走势。\n")
        f.write("模型结合时间序列趋势建模（ARIMAX）、波动率建模（GARCH）和\n")
        f.write("选举事件情景模拟，通过Monte Carlo方法生成三种情景下的预测路径。\n\n")

        # 2. 数据说明
        f.write("二、数据说明\n")
        f.write("-" * 80 + "\n")
        f.write(f"数据时间范围: {df['date'].min().date()} 至 {df['date'].max().date()}\n")
        f.write(f"数据频率: 周度\n")
        f.write(f"观测值数量: {len(df)} 周\n")
        f.write(f"当前纳斯达克指数: {df['close'].iloc[-1]:.2f}\n\n")

        f.write("数据来源:\n")
        f.write("  - 纳斯达克综合指数: 周度收盘价\n")
        f.write("  - VIX恐慌指数: 周度数据\n")
        f.write("  - 选举虚拟变量: 中期选举前26周（6个月）标记为1\n")
        f.write("    中期选举年份: 2022, 2018, 2014, 2010, 2006, 2002, 1998\n")
        f.write(f"    历史数据中标记周数: {df['election_dummy'].sum()} 周\n\n")

        # 3. ARIMAX模型
        f.write("三、收益率趋势模型 (ARIMAX)\n")
        f.write("-" * 80 + "\n")
        f.write("ARIMAX模型用于预测纳斯达克指数的对数收益率。\n\n")

        f.write("模型公式:\n")
        f.write("  r_t = α + φ₁·r_{t-1} + β₁·VIX_t + β₂·Election_t + ε_t + θ₁·ε_{t-1}\n\n")
        f.write("  其中:\n")
        f.write("    r_t        = 对数收益率（因变量）\n")
        f.write("    r_{t-1}    = 滞后1期收益率（AR项）\n")
        f.write("    VIX_t      = VIX恐慌指数（外生变量）\n")
        f.write("    Election_t = 选举虚拟变量（外生变量，选举前26周=1）\n")
        f.write("    ε_t        = 白噪声误差项\n")
        f.write("    ε_{t-1}    = 滞后1期误差项（MA项）\n\n")

        f.write("经济解释:\n")
        f.write("  - VIX系数β₁预期为负: VIX上升表示市场恐慌增加，收益率下降\n")
        f.write("  - 选举系数β₂可正可负: 取决于历史选举前市场表现\n")
        f.write("  - 注: EPU已剔除以避免多重共线性问题（VIX与EPU高度相关）\n\n")

        f.write("模型参数:\n")
        params = arimax_model.params
        param_names = params.index if hasattr(params, 'index') else range(len(params))
        param_values = params.values if hasattr(params, 'values') else params

        for i, name in enumerate(param_names):
            value = param_values[i]
            f.write(f"  {name}: {value:.6f}\n")

        f.write("\n选举事件影响分析:\n")
        election_interp = interpret_election_effect(arimax_model)
        f.write(election_interp + "\n")

        # 4. GARCH模型
        f.write("四、波动率模型 (GARCH)\n")
        f.write("-" * 80 + "\n")
        f.write("GARCH(1,1)模型用于预测收益率的条件波动率。\n\n")

        f.write("模型公式:\n")
        f.write("  σ²_t = ω + α·ε²_{t-1} + β·σ²_{t-1}\n\n")
        f.write("  其中:\n")
        f.write("    σ²_t      = 条件方差（波动率平方，因变量）\n")
        f.write("    ε²_{t-1}  = 滞后1期残差平方（ARCH项）\n")
        f.write("    σ²_{t-1}  = 滞后1期条件方差（GARCH项）\n")
        f.write("    ω         = 常数项（必须为正）\n")
        f.write("    α         = ARCH系数（必须为正）\n")
        f.write("    β         = GARCH系数（必须为正）\n")
        f.write("    约束条件: α + β < 1（保证平稳性）\n\n")

        f.write("经济解释:\n")
        f.write("  - α捕捉市场对新信息（冲击）的反应速度\n")
        f.write("  - β捕捉波动率的持久性\n")
        f.write("  - α+β接近1表示波动率高度持续\n\n")

        f.write("GARCH模型参数:\n")
        garch_params = garch_results['garch_diagnostics']['params']
        if isinstance(garch_params, dict):
            for name, value in garch_params.items():
                f.write(f"  {name}: {value:.6f}\n")
        else:
            # 如果不是字典，尝试遍历
            try:
                for name in garch_params:
                    value = garch_params[name]
                    f.write(f"  {name}: {value:.6f}\n")
            except:
                f.write(f"  参数: {str(garch_params)}\n")

        # 5. 情景分析
        f.write("\n五、情景分析与预测结果\n")
        f.write("-" * 80 + "\n")
        f.write("本模型构建了三种情景，通过Monte Carlo模拟10,000条路径，\n")
        f.write("预测未来35周（约8个月，2026年3月-10月）纳斯达克指数的可能走势。\n\n")

        f.write("情景设置:\n")
        f.write("  - 基准情景: 使用模型预测值，适度调低收益预期（原预测×0.7）\n")
        f.write("  - 乐观情景: 收益率相对基准上调，波动率下调15%\n")
        f.write("  - 悲观情景: 收益率大幅下调并加入负向冲击，波动率上调40%\n\n")

        summary_df = create_summary_table(scenario_results)
        f.write(summary_df.to_string(index=False) + "\n\n")

        # 6. 风险提示
        f.write("六、模型局限与风险提示\n")
        f.write("-" * 80 + "\n")
        f.write("1. 本模型基于历史数据和统计规律，未来市场可能出现超出模型预期的情况。\n")
        f.write("2. 选举事件的影响可能因具体政治环境而异，模型仅能捕捉历史平均效应。\n")
        f.write("3. 外生变量（VIX）的未来值采用近期平均，实际可能出现较大波动。\n")
        f.write("4. 极端事件（如金融危机、政策突变）可能导致预测失效。\n")
        f.write("5. EPU已从模型中剔除以避免多重共线性，但这可能损失部分信息。\n")
        f.write("6. Monte Carlo模拟假设收益率服从正态分布，实际市场存在厚尾现象。\n")
        f.write("7. 投资者应结合其他信息源和专业判断，谨慎决策。\n\n")

        f.write("=" * 80 + "\n")
        f.write("报告生成时间: " + datetime.now().strftime("%Y-%m-%d %H:%M:%S") + "\n")
        f.write("=" * 80 + "\n")

    print(f"  模型说明文档已保存: {output_file}")


def main():
    """
    主执行流程
    """
    print("\n" + "=" * 80)
    print("纳斯达克指数预判模型 - 完整执行流程")
    print("=" * 80 + "\n")

    # ========== 第1步: 数据预处理 ==========
    print("\n【第1步】 数据预处理")
    df, diag = prepare_modeling_data(
        nasdaq_file='nasdaq_composite.csv',
        vix_file='VIX_history.csv',
        epu_file='EPU_history.xlsx',
        start_date='2008-01-01'
    )

    # ========== 第2步: ARIMAX建模 ==========
    print("\n【第2步】 ARIMAX收益率趋势建模")
    arimax_model, arimax_diag, arimax_forecast = build_arimax_model(
        df,
        max_p=5,
        max_q=5,
        exog_vars=['vix', 'election_dummy'],
        forecast_steps=35
    )

    # ========== 第3步: GARCH建模 ==========
    print("\n【第3步】 GARCH波动率建模")
    garch_results = build_garch_models(df, test_arch=True, horizon=35)
    comparison, best_model = compare_garch_models(garch_results)

    # ========== 第4步: 情景分析与Monte Carlo模拟 ==========
    print("\n【第4步】 情景分析与Monte Carlo模拟")

    # 获取初始价格
    initial_price = df['close'].iloc[-1]

    # 估计基准参数
    base_return, base_volatility = estimate_base_parameters(
        arimax_forecast,
        garch_results['garch_forecast']
    )

    # 运行情景分析
    scenario_results = run_scenario_analysis(
        initial_price=initial_price,
        base_return=base_return,
        base_volatility=base_volatility,
        n_simulations=10000,
        n_steps=35
    )

    # ========== 第5步: 生成图表 ==========
    print("\n【第5步】 生成可视化图表")
    # 确保输出目录存在
    _ensure_output_dir('output')

    plot_historical_data(df)
    plot_returns_and_volatility(df, garch_results)
    plot_forecast_paths(df, scenario_results, n_weeks=35)
    plot_volatility_forecast(garch_results, horizon=35)
    plot_final_distribution(scenario_results, n_weeks=35)
    plot_arimax_forecast_with_history(df, arimax_forecast)
    plot_election_vs_non_election_vix()

    # ========== 第6步: 保存结果 ==========
    print("\n【第6步】 保存预测结果")
    save_results_to_csv(scenario_results, arimax_forecast, garch_results)

    # ========== 第7步: 生成模型报告 ==========
    print("\n【第7步】 生成模型说明文档")
    generate_model_report(df, arimax_model, garch_results, scenario_results)

    # ========== 完成 ==========
    print("\n" + "=" * 80)
    print("所有任务已完成!")
    print("=" * 80)
    print("\n输出文件位置:")
    print("  - 图表: output/*.png")
    print("  - 预测结果: output/*.csv")
    print("  - 模型说明: output/model_report.txt")
    print("\n" + "=" * 80 + "\n")


if __name__ == "__main__":
    main()

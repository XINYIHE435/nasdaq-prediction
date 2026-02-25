"""
情景分析与Monte Carlo模拟模块
构建三种情景（基准、乐观、悲观）并进行路径模拟
"""

import numpy as np
import pandas as pd
from scipy import stats
import warnings

warnings.filterwarnings('ignore')


def create_scenarios(base_return, base_volatility):
    """
    创建三种情景参数

    Args:
        base_return: 基准预期收益率（周度）
        base_volatility: 基准波动率（周度）

    Returns:
        三种情景的参数字典
    """
    scenarios = {
        'baseline': {
            'name': '基准情景',
            'mean_return': base_return,
            'volatility': base_volatility,
            'description': '调整后的基准预测（原ARIMAX预测×0.4）'
        },
        'optimistic': {
            'name': '乐观情景',
            'mean_return': base_return * 1.3,  # 相对基准上调30%
            'volatility': base_volatility * 0.85,  # 波动率下调15%
            'description': '收益率相对基准上调30%，波动率下调15%'
        },
        'pessimistic': {
            'name': '悲观情景',
            'mean_return': base_return * 0.2 - 0.001,  # 大幅下调并加入负向冲击
            'volatility': base_volatility * 1.4,  # 波动率上调40%
            'description': '收益率大幅下调并加入负向冲击，波动率上调40%'
        }
    }

    return scenarios


def monte_carlo_simulation(initial_price, mean_return, volatility,
                            n_simulations=10000, n_steps=12, random_seed=42):
    """
    Monte Carlo路径模拟

    Args:
        initial_price: 初始价格
        mean_return: 预期收益率（周度）
        volatility: 波动率（周度）
        n_simulations: 模拟次数
        n_steps: 模拟步数（周）
        random_seed: 随机种子

    Returns:
        模拟路径矩阵 (n_simulations x n_steps+1)
    """
    np.random.seed(random_seed)

    # 初始化路径矩阵
    paths = np.zeros((n_simulations, n_steps + 1))
    paths[:, 0] = initial_price

    # 生成随机收益率
    for t in range(1, n_steps + 1):
        # 使用几何布朗运动
        random_returns = np.random.normal(
            loc=mean_return - 0.5 * volatility**2,
            scale=volatility,
            size=n_simulations
        )
        paths[:, t] = paths[:, t-1] * np.exp(random_returns)

    return paths


def calculate_path_statistics(paths, confidence_level=0.95):
    """
    计算路径统计指标

    Args:
        paths: 模拟路径矩阵
        confidence_level: 置信水平

    Returns:
        统计指标字典
    """
    n_simulations, n_steps = paths.shape

    # 最终价格分布
    final_prices = paths[:, -1]

    # 计算统计量
    mean_final = np.mean(final_prices)
    median_final = np.median(final_prices)
    std_final = np.std(final_prices)

    # 置信区间
    alpha = 1 - confidence_level
    lower_percentile = alpha / 2
    upper_percentile = 1 - alpha / 2

    ci_lower = np.percentile(final_prices, lower_percentile * 100)
    ci_upper = np.percentile(final_prices, upper_percentile * 100)

    # 上涨概率（最终价格 > 初始价格）
    initial_price = paths[0, 0]
    prob_up = np.mean(final_prices > initial_price)

    # 最大回撤
    max_drawdowns = []
    for i in range(n_simulations):
        path = paths[i, :]
        running_max = np.maximum.accumulate(path)
        drawdown = (path - running_max) / running_max
        max_drawdowns.append(drawdown.min())

    mean_max_drawdown = np.mean(max_drawdowns)
    worst_max_drawdown = np.min(max_drawdowns)

    # 预期收益率
    expected_return = (mean_final - initial_price) / initial_price

    statistics = {
        'mean_final_price': mean_final,
        'median_final_price': median_final,
        'std_final_price': std_final,
        'ci_lower': ci_lower,
        'ci_upper': ci_upper,
        'confidence_level': confidence_level,
        'prob_up': prob_up,
        'expected_return': expected_return,
        'mean_max_drawdown': mean_max_drawdown,
        'worst_max_drawdown': worst_max_drawdown,
        'initial_price': initial_price
    }

    return statistics


def run_scenario_analysis(initial_price, base_return, base_volatility,
                          n_simulations=10000, n_steps=12):
    """
    运行完整的情景分析

    Args:
        initial_price: 初始价格
        base_return: 基准收益率（周度）
        base_volatility: 基准波动率（周度）
        n_simulations: 模拟次数
        n_steps: 模拟步数

    Returns:
        三种情景的模拟结果
    """
    print("\n" + "=" * 60)
    print("情景分析与Monte Carlo模拟")
    print("=" * 60)

    # 计算年化指标
    annualized_return = base_return * 52
    annualized_volatility = base_volatility * np.sqrt(52)

    print(f"\n原始模型预测（ARIMAX平均）:")
    print(f"  - 周度收益率: {base_return:.4f} ({base_return*100:.2f}%)")
    print(f"  - 年化收益率: {annualized_return:.4f} ({annualized_return*100:.2f}%)")
    print(f"  - 周度波动率: {base_volatility:.4f} ({base_volatility*100:.2f}%)")
    print(f"  - 年化波动率: {annualized_volatility:.4f} ({annualized_volatility*100:.2f}%)")

    # 调整：纳斯达克历史年化收益率约10-12%，远低于原始预测
    # 将基准收益率调整为更合理的水平
    adjusted_base_return = base_return * 0.4  # 大幅下调至40%
    adjusted_annualized = adjusted_base_return * 52

    print(f"\n调整后参数（用于情景分析）:")
    print(f"  - 调整后周度收益率: {adjusted_base_return:.4f} ({adjusted_base_return*100:.2f}%)")
    print(f"  - 调整后年化收益率: {adjusted_annualized:.4f} ({adjusted_annualized*100:.2f}%)")
    print(f"  - 说明: ARIMAX模型基于18年牛市数据训练，预测偏乐观")
    print(f"  - 调整理由: 纳斯达克历史年化收益率约10-12%，远低于原始预测")

    print(f"\nMonte Carlo模拟参数:")
    print(f"  - 初始价格: {initial_price:.2f}")
    print(f"  - 模拟次数: {n_simulations:,}")
    print(f"  - 预测周数: {n_steps}")

    # 创建情景（使用调整后的收益率）
    scenarios = create_scenarios(adjusted_base_return, base_volatility)

    results = {}

    # 对每个情景进行模拟
    for scenario_key, scenario in scenarios.items():
        print(f"\n{'-' * 60}")
        print(f"情景: {scenario['name']}")
        print(f"描述: {scenario['description']}")
        print(f"{'-' * 60}")

        # Monte Carlo模拟
        print(f"  正在进行Monte Carlo模拟...")
        paths = monte_carlo_simulation(
            initial_price=initial_price,
            mean_return=scenario['mean_return'],
            volatility=scenario['volatility'],
            n_simulations=n_simulations,
            n_steps=n_steps,
            random_seed=42 if scenario_key == 'baseline' else None
        )

        # 计算统计指标
        stats = calculate_path_statistics(paths)

        # 输出结果
        print(f"\n  预测结果:")
        print(f"    - 预期最终价格: {stats['mean_final_price']:.2f}")
        print(f"    - 中位数价格: {stats['median_final_price']:.2f}")
        print(f"    - 95%置信区间: [{stats['ci_lower']:.2f}, {stats['ci_upper']:.2f}]")
        print(f"    - 上涨概率: {stats['prob_up']*100:.2f}%")
        print(f"    - 预期收益率: {stats['expected_return']*100:.2f}%")
        print(f"    - 平均最大回撤: {stats['mean_max_drawdown']*100:.2f}%")
        print(f"    - 最坏最大回撤: {stats['worst_max_drawdown']*100:.2f}%")

        results[scenario_key] = {
            'scenario': scenario,
            'paths': paths,
            'statistics': stats
        }

    print("\n" + "=" * 60)
    print("情景分析完成")
    print("=" * 60 + "\n")

    return results


def create_summary_table(scenario_results):
    """
    创建汇总表格

    Args:
        scenario_results: 情景分析结果

    Returns:
        汇总表DataFrame
    """
    summary_data = []

    for scenario_key in ['baseline', 'optimistic', 'pessimistic']:
        result = scenario_results[scenario_key]
        scenario = result['scenario']
        stats = result['statistics']

        summary_data.append({
            '情景': scenario['name'],
            '预期最终价格': f"{stats['mean_final_price']:.2f}",
            '95%置信区间下限': f"{stats['ci_lower']:.2f}",
            '95%置信区间上限': f"{stats['ci_upper']:.2f}",
            '上涨概率': f"{stats['prob_up']*100:.2f}%",
            '预期收益率': f"{stats['expected_return']*100:.2f}%",
            '平均最大回撤': f"{stats['mean_max_drawdown']*100:.2f}%"
        })

    summary_df = pd.DataFrame(summary_data)
    return summary_df


def calculate_percentile_paths(paths, percentiles=[5, 25, 50, 75, 95]):
    """
    计算不同分位数的路径

    Args:
        paths: 模拟路径矩阵
        percentiles: 分位数列表

    Returns:
        分位数路径DataFrame
    """
    n_steps = paths.shape[1]

    percentile_paths = {}
    for p in percentiles:
        percentile_paths[f'p{p}'] = np.percentile(paths, p, axis=0)

    # 均值路径
    percentile_paths['mean'] = np.mean(paths, axis=0)

    df = pd.DataFrame(percentile_paths)
    df['step'] = range(n_steps)

    return df


def estimate_base_parameters(arimax_forecast, garch_forecast):
    """
    从ARIMAX和GARCH预测中估计基准参数

    Args:
        arimax_forecast: ARIMAX收益率预测
        garch_forecast: GARCH波动率预测

    Returns:
        基准收益率和波动率
    """
    # 使用预测的平均值作为基准参数
    base_return = arimax_forecast['forecast_return'].mean()
    base_volatility = garch_forecast['volatility'].mean()

    return base_return, base_volatility


if __name__ == "__main__":
    # 测试情景分析
    from data_preprocess import prepare_modeling_data
    from arimax_model import build_arimax_model
    from garch_model import build_garch_models

    # 准备数据
    df, _ = prepare_modeling_data(
        'nasdaq_composite.csv',
        'VIX_history.csv',
        'EPU_history.xlsx'
    )

    # 建立模型
    arimax_model, arimax_diag, arimax_forecast = build_arimax_model(df)
    garch_results = build_garch_models(df)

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
        n_steps=12
    )

    # 生成汇总表
    summary = create_summary_table(scenario_results)
    print("\n情景分析汇总表:")
    print(summary.to_string(index=False))

"""
GARCH波动率建模模块
使用GARCH和GARCH-X模型预测波动率
"""

import numpy as np
import pandas as pd
from arch import arch_model
from arch.univariate import GARCH, ConstantMean
from statsmodels.stats.diagnostic import het_arch
import warnings

warnings.filterwarnings('ignore')


def test_arch_effect(returns, lags=5):
    """
    检验ARCH效应（LM检验）

    Args:
        returns: 收益率序列
        lags: 滞后阶数

    Returns:
        检验结果字典
    """
    print("\n执行ARCH效应检验 (LM Test)...")

    # ARCH LM检验
    lm_test = het_arch(returns.dropna(), nlags=lags)

    result = {
        'lm_statistic': lm_test[0],
        'lm_pvalue': lm_test[1],
        'f_statistic': lm_test[2],
        'f_pvalue': lm_test[3],
        'has_arch_effect': lm_test[1] < 0.05
    }

    print(f"  - LM统计量: {result['lm_statistic']:.4f}")
    print(f"  - p值: {result['lm_pvalue']:.4f}")
    print(f"  - ARCH效应: {'存在' if result['has_arch_effect'] else '不存在'}")

    return result


def fit_garch_model(returns, p=1, q=1):
    """
    拟合标准GARCH(p,q)模型

    Args:
        returns: 收益率序列（百分比形式，乘以100）
        p: ARCH阶数
        q: GARCH阶数

    Returns:
        拟合后的模型对象
    """
    print(f"\n拟合GARCH({p},{q})模型...")

    # 将收益率转换为百分比（ARCH库要求）
    returns_pct = returns * 100

    # 构建GARCH模型
    model = arch_model(
        returns_pct,
        mean='Constant',
        vol='GARCH',
        p=p,
        q=q,
        rescale=False
    )

    # 拟合模型
    fitted = model.fit(disp='off', show_warning=False)

    print("  模型拟合完成")

    return fitted


def fit_garchx_model(df, p=1, q=1, exog_vars=['vix']):
    """
    拟合含外生变量的GARCH-X模型

    注意：arch库的GARCH模型不直接支持波动率方程中的外生变量
    这里使用一个简化版本：在均值方程中加入外生变量

    Args:
        df: 数据DataFrame
        p: ARCH阶数
        q: GARCH阶数
        exog_vars: 外生变量列表（默认: VIX）

    Returns:
        拟合后的模型对象, 标准化器
    """
    print(f"\n拟合GARCH-X({p},{q})模型（含外生变量）...")

    returns_pct = df['log_return'].values * 100
    exog = df[exog_vars].values

    # 标准化外生变量
    exog_mean = exog.mean(axis=0)
    exog_std = exog.std(axis=0)
    exog_scaled = (exog - exog_mean) / exog_std
    scaler = {'mean': exog_mean, 'std': exog_std}

    # 构建GARCH模型（在均值方程中加入外生变量）
    model = arch_model(
        returns_pct,
        x=exog_scaled,
        mean='ARX',
        lags=1,
        vol='GARCH',
        p=p,
        q=q,
        rescale=False
    )

    fitted = model.fit(disp='off', show_warning=False)

    print("  模型拟合完成")

    return fitted, scaler


def garch_diagnostics(fitted_model, model_name='GARCH'):
    """
    GARCH模型诊断

    Args:
        fitted_model: 拟合后的模型
        model_name: 模型名称

    Returns:
        诊断结果字典
    """
    print(f"\n{'=' * 60}")
    print(f"{model_name}模型诊断结果")
    print(f"{'=' * 60}")

    # 1. 模型摘要
    print("\n[1] 模型参数估计:")
    print(fitted_model.summary())

    # 2. 参数显著性
    print("\n[2] 参数显著性:")
    params = fitted_model.params
    pvalues = fitted_model.pvalues

    param_names = params.index if hasattr(params, 'index') else range(len(params))
    pvalues_array = pvalues.values if hasattr(pvalues, 'values') else pvalues

    for i, param_name in enumerate(param_names):
        pval = pvalues_array[i]
        param_val = params.iloc[i] if hasattr(params, 'iloc') else params[i]
        significance = "***" if pval < 0.01 else ("**" if pval < 0.05 else ("*" if pval < 0.1 else ""))
        print(f"  - {param_name}: {param_val:.6f}, p-value = {pval:.4f} {significance}")

    # 3. 条件波动率
    cond_vol = fitted_model.conditional_volatility

    print("\n[3] 条件波动率统计:")
    print(f"  - 均值: {cond_vol.mean():.4f}")
    print(f"  - 标准差: {cond_vol.std():.4f}")
    print(f"  - 最小值: {cond_vol.min():.4f}")
    print(f"  - 最大值: {cond_vol.max():.4f}")

    # 诊断结果
    diagnostics = {
        'aic': fitted_model.aic,
        'bic': fitted_model.bic,
        'loglikelihood': fitted_model.loglikelihood,
        'params': params.to_dict() if hasattr(params, 'to_dict') else dict(zip(param_names, params)),
        'pvalues': pvalues.to_dict() if hasattr(pvalues, 'to_dict') else dict(zip(param_names, pvalues_array)),
        'conditional_volatility': cond_vol
    }

    print(f"\n{'=' * 60}\n")

    return diagnostics


def forecast_volatility(fitted_model, horizon=12, exog_forecast=None):
    """
    预测未来波动率

    Args:
        fitted_model: 拟合后的GARCH模型
        horizon: 预测期数
        exog_forecast: 未来外生变量值（如果模型包含外生变量）

    Returns:
        预测波动率DataFrame
    """
    print(f"\n预测未来{horizon}周波动率...")

    # 预测
    if exog_forecast is not None:
        # 包含外生变量的预测
        forecast = fitted_model.forecast(horizon=horizon, x=exog_forecast, reindex=False)
    else:
        # 不包含外生变量的预测
        forecast = fitted_model.forecast(horizon=horizon, reindex=False)

    # 提取波动率预测（转换回小数形式）
    volatility_forecast = np.sqrt(forecast.variance.values[-1, :])

    forecast_df = pd.DataFrame({
        'horizon': range(1, horizon + 1),
        'volatility': volatility_forecast / 100  # 转换回小数形式
    })

    print("  预测完成")
    print(forecast_df)

    return forecast_df


def build_garch_models(df, test_arch=True, horizon=35):
    """
    完整的GARCH建模流程

    Args:
        df: 数据DataFrame
        test_arch: 是否先检验ARCH效应
        horizon: 预测期数（默认35周）

    Returns:
        GARCH模型、GARCH-X模型、诊断结果、预测结果
    """
    print("\n" + "=" * 60)
    print("GARCH波动率建模")
    print("=" * 60)

    returns = df['log_return'].dropna()

    # 1. ARCH效应检验
    if test_arch:
        arch_test = test_arch_effect(returns)
    else:
        arch_test = None

    # 2. 拟合标准GARCH(1,1)模型
    print("\n" + "-" * 60)
    print("模型1: GARCH(1,1)")
    print("-" * 60)
    garch_model = fit_garch_model(returns)
    garch_diag = garch_diagnostics(garch_model, 'GARCH(1,1)')
    garch_forecast = forecast_volatility(garch_model, horizon=horizon)

    # 3. 拟合GARCH-X模型（含外生变量）
    print("\n" + "-" * 60)
    print("模型2: GARCH-X (含VIX)")
    print("-" * 60)
    df_model = df.dropna(subset=['log_return'])
    garchx_model, scaler = fit_garchx_model(df_model, exog_vars=['vix'])
    garchx_diag = garch_diagnostics(garchx_model, 'GARCH-X')

    # 为GARCH-X预测准备外生变量
    # 使用最近12周的平均值作为未来外生变量
    try:
        recent_exog = df_model[['vix']].tail(12).mean().values
        # 标准化
        exog_scaled = (recent_exog - scaler['mean']) / scaler['std']
        # 使用字典格式
        exog_forecast_dict = {'x0': np.full(horizon, exog_scaled[0])}

        garchx_forecast = forecast_volatility(garchx_model, horizon=horizon, exog_forecast=exog_forecast_dict)
    except Exception as e:
        print(f"  警告: GARCH-X预测失败 ({str(e)}), 使用GARCH(1,1)预测结果")
        garchx_forecast = garch_forecast.copy()

    print("\n" + "=" * 60)
    print("GARCH建模完成")
    print("=" * 60 + "\n")

    results = {
        'arch_test': arch_test,
        'garch_model': garch_model,
        'garch_diagnostics': garch_diag,
        'garch_forecast': garch_forecast,
        'garchx_model': garchx_model,
        'garchx_diagnostics': garchx_diag,
        'garchx_forecast': garchx_forecast,
        'scaler': scaler
    }

    return results


def compare_garch_models(garch_results):
    """
    比较GARCH和GARCH-X模型

    Args:
        garch_results: GARCH建模结果字典

    Returns:
        比较结果
    """
    print("\n" + "=" * 60)
    print("GARCH模型比较")
    print("=" * 60)

    garch_diag = garch_results['garch_diagnostics']
    garchx_diag = garch_results['garchx_diagnostics']

    comparison = pd.DataFrame({
        'Metric': ['AIC', 'BIC', 'Log-Likelihood'],
        'GARCH(1,1)': [
            garch_diag['aic'],
            garch_diag['bic'],
            garch_diag['loglikelihood']
        ],
        'GARCH-X': [
            garchx_diag['aic'],
            garchx_diag['bic'],
            garchx_diag['loglikelihood']
        ]
    })

    print("\n模型比较:")
    print(comparison.to_string(index=False))

    # 判断哪个模型更好
    if garchx_diag['aic'] < garch_diag['aic']:
        best_model = 'GARCH-X'
    else:
        best_model = 'GARCH(1,1)'

    print(f"\n推荐模型: {best_model} (基于AIC准则)")
    print("=" * 60 + "\n")

    return comparison, best_model


if __name__ == "__main__":
    # 测试GARCH建模
    from data_preprocess import prepare_modeling_data

    df, _ = prepare_modeling_data(
        'nasdaq_composite.csv',
        'VIX_history.csv',
        'EPU_history.xlsx'
    )

    results = build_garch_models(df)
    comparison, best = compare_garch_models(results)

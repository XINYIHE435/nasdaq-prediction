"""
ARIMAX收益率趋势建模模块
使用ARIMAX模型预测纳斯达克指数收益率
包含VIX、EPU和选举虚拟变量作为外生变量
"""

import numpy as np
import pandas as pd
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.tsa.stattools import acf, pacf
import itertools
import warnings

warnings.filterwarnings('ignore')


def select_arima_order(returns, max_p=5, max_q=5, criterion='aic'):
    """
    自动选择最优ARIMA(p,q)阶数

    Args:
        returns: 收益率序列
        max_p: AR最大阶数
        max_q: MA最大阶数
        criterion: 信息准则 ('aic' 或 'bic')

    Returns:
        最优阶数元组 (p, q)
    """
    print("\n开始选择最优ARIMA阶数...")

    best_criterion = np.inf
    best_order = (0, 0)

    # 尝试不同的p和q组合
    for p in range(max_p + 1):
        for q in range(max_q + 1):
            try:
                model = SARIMAX(returns, order=(p, 0, q), trend='c')
                fitted = model.fit(disp=False, maxiter=200)

                if criterion == 'aic':
                    current_criterion = fitted.aic
                else:
                    current_criterion = fitted.bic

                if current_criterion < best_criterion:
                    best_criterion = current_criterion
                    best_order = (p, q)

            except Exception:
                continue

    print(f"  最优阶数: ARIMA{best_order}")
    print(f"  {criterion.upper()}: {best_criterion:.2f}")

    return best_order


def fit_arimax_model(df, p, q, exog_vars=['vix', 'election_dummy']):
    """
    拟合ARIMAX模型

    Args:
        df: 包含收益率和外生变量的DataFrame
        p: AR阶数
        q: MA阶数
        exog_vars: 外生变量列表（默认: VIX和选举虚拟变量）

    Returns:
        拟合后的模型对象
    """
    print("\n拟合ARIMAX模型...")

    # 准备内生变量（收益率）
    endog = df['log_return'].values

    # 准备外生变量
    exog = df[exog_vars].values

    # 拟合模型
    model = SARIMAX(
        endog,
        exog=exog,
        order=(p, 0, q),
        trend='c'
    )

    fitted_model = model.fit(disp=False, maxiter=500)

    print("  模型拟合完成")

    return fitted_model


def model_diagnostics(fitted_model, model_name='ARIMAX'):
    """
    模型诊断：输出参数显著性、拟合优度、残差检验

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

    # 2. 拟合优度
    print("\n[2] 模型拟合优度:")
    print(f"  - AIC: {fitted_model.aic:.2f}")
    print(f"  - BIC: {fitted_model.bic:.2f}")
    print(f"  - Log-Likelihood: {fitted_model.llf:.2f}")

    # 3. 残差白噪声检验（Ljung-Box检验）
    print("\n[3] 残差白噪声检验 (Ljung-Box):")
    residuals = fitted_model.resid
    lb_test = acorr_ljungbox(residuals, lags=[10, 15, 20], return_df=True)
    print(lb_test)

    # 判断残差是否为白噪声
    is_white_noise = (lb_test['lb_pvalue'] > 0.05).all()
    print(f"\n  残差是否为白噪声: {'是' if is_white_noise else '否'}")

    # 4. 参数显著性
    print("\n[4] 参数显著性 (p < 0.05为显著):")
    params = fitted_model.params
    pvalues = fitted_model.pvalues

    param_names = params.index if hasattr(params, 'index') else range(len(params))
    pvalues_array = pvalues.values if hasattr(pvalues, 'values') else pvalues

    for i, param_name in enumerate(param_names):
        pval = pvalues_array[i]
        significance = "***" if pval < 0.01 else ("**" if pval < 0.05 else ("*" if pval < 0.1 else ""))
        print(f"  - {param_name}: p-value = {pval:.4f} {significance}")

    # 返回诊断结果
    diagnostics = {
        'aic': fitted_model.aic,
        'bic': fitted_model.bic,
        'llf': fitted_model.llf,
        'params': params.to_dict() if hasattr(params, 'to_dict') else dict(zip(param_names, params)),
        'pvalues': pvalues.to_dict() if hasattr(pvalues, 'to_dict') else dict(zip(param_names, pvalues_array)),
        'is_white_noise': is_white_noise,
        'residuals': residuals
    }

    print(f"\n{'=' * 60}\n")

    return diagnostics


def forecast_returns(fitted_model, df, exog_vars, steps=12):
    """
    预测未来收益率

    Args:
        fitted_model: 拟合后的ARIMAX模型
        df: 原始数据DataFrame
        exog_vars: 外生变量列表
        steps: 预测步数（周）

    Returns:
        预测结果DataFrame
    """
    print(f"\n预测未来{steps}周收益率...")

    # 获取最后一个观测值的外生变量
    last_exog = df[exog_vars].iloc[-1].values

    # 假设未来外生变量保持不变（或根据趋势调整）
    # 这里使用最近12周的平均值作为未来值
    recent_exog = df[exog_vars].tail(12).mean().values

    # 构建未来外生变量矩阵
    future_exog = np.tile(recent_exog, (steps, 1))

    # 预测
    forecast = fitted_model.forecast(steps=steps, exog=future_exog)

    # 生成未来日期
    last_date = df['date'].max()
    future_dates = pd.date_range(start=last_date, periods=steps + 1, freq='W-FRI')[1:]

    # 创建预测结果DataFrame
    forecast_df = pd.DataFrame({
        'date': future_dates,
        'forecast_return': forecast
    })

    print(f"  预测完成，未来{steps}周预期收益率:")
    print(forecast_df)

    return forecast_df


def build_arimax_model(df, max_p=5, max_q=5,
                       exog_vars=['vix', 'election_dummy'],
                       forecast_steps=35):
    """
    完整的ARIMAX建模流程

    Args:
        df: 数据DataFrame
        max_p: AR最大阶数
        max_q: MA最大阶数
        exog_vars: 外生变量列表（默认: VIX和选举虚拟变量）
        forecast_steps: 预测步数（默认35周，约8个月）

    Returns:
        拟合模型、诊断结果、预测结果
    """
    print("\n" + "=" * 60)
    print("ARIMAX收益率趋势建模")
    print("=" * 60)

    # 1. 自动选择阶数
    returns = df['log_return'].dropna()
    p, q = select_arima_order(returns, max_p=max_p, max_q=max_q)

    # 2. 拟合ARIMAX模型
    fitted_model = fit_arimax_model(df, p, q, exog_vars=exog_vars)

    # 3. 模型诊断
    diagnostics = model_diagnostics(fitted_model)

    # 4. 未来预测
    forecast_df = forecast_returns(fitted_model, df, exog_vars, steps=forecast_steps)

    print("\n" + "=" * 60)
    print("ARIMAX建模完成")
    print("=" * 60 + "\n")

    return fitted_model, diagnostics, forecast_df


def interpret_election_effect(fitted_model):
    """
    解释选举事件变量的经济含义

    Args:
        fitted_model: 拟合后的ARIMAX模型

    Returns:
        解释文本
    """
    params = fitted_model.params
    pvalues = fitted_model.pvalues

    # 获取参数名称
    param_names = params.index if hasattr(params, 'index') else list(range(len(params)))

    # 查找选举变量的参数
    election_param_names = [str(name) for name in param_names if 'election' in str(name).lower()]

    if not election_param_names:
        # 尝试查找x3（第4个外生变量，通常是选举变量）
        x_params = [str(name) for name in param_names if str(name).startswith('x')]
        if len(x_params) >= 3:  # x1=VIX, x2=EPU, x3=election
            election_param_names = [x_params[2] if len(x_params) > 2 else None]

    if not election_param_names or election_param_names[0] is None:
        return "\n选举事件影响分析:\n  模型中未找到选举变量或选举变量不显著\n"

    election_param = election_param_names[0]

    # 获取参数值
    param_idx = list(param_names).index(election_param) if election_param in list(param_names) else None
    if param_idx is None:
        return "\n选举事件影响分析:\n  模型中未找到选举变量\n"

    coef = params[param_idx] if hasattr(params, '__getitem__') else params.iloc[param_idx]
    pval = pvalues[param_idx] if hasattr(pvalues, '__getitem__') else pvalues.iloc[param_idx]

    interpretation = f"\n选举事件影响分析:\n"
    interpretation += f"  - 回归系数: {coef:.6f}\n"
    interpretation += f"  - p值: {pval:.4f}\n"
    interpretation += f"  - 显著性: {'显著' if pval < 0.05 else '不显著'}\n\n"

    if pval < 0.05:
        direction = "正向" if coef > 0 else "负向"
        interpretation += f"  经济解释:\n"
        interpretation += f"  选举事件对纳斯达克收益率有{direction}影响。\n"

        if coef > 0:
            interpretation += f"  选举前12周内，市场倾向于上涨，\n"
            interpretation += f"  周平均收益率增加约{coef*100:.3f}%。\n"
        else:
            interpretation += f"  选举前12周内，市场倾向于波动或下跌，\n"
            interpretation += f"  周平均收益率降低约{abs(coef)*100:.3f}%。\n"
    else:
        interpretation += f"  经济解释:\n"
        interpretation += f"  选举事件对纳斯达克收益率无显著影响。\n"

    return interpretation


if __name__ == "__main__":
    # 测试ARIMAX建模
    from data_preprocess import prepare_modeling_data

    df, _ = prepare_modeling_data(
        'nasdaq_composite.csv',
        'VIX_history.csv',
        'EPU_history.xlsx'
    )

    model, diag, forecast = build_arimax_model(df)

    # 输出选举效应解释
    print(interpret_election_effect(model))

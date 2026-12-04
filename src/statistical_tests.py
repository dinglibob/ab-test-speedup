import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import KFold


def lift_fn(s):
    t = s.loc[s['group'] == 'treatment', 'post_revenue']
    c = s.loc[s['group'] == 'control', 'post_revenue']
    return (t.mean() - c.mean()) / c.mean() * 100


def cuped_pvalue(s):
    """theta оцениваем на контроле внутри текущего префикса."""
    ctrl = s['group'] == 'control'
    if ctrl.sum() < 100:
        return None
    y_adj, _ = apply_cuped(s['post_revenue'], s['pre_revenue'], hist_mask=ctrl)
    return welch_pvalue(y_adj, s['group'])


def ml_cuped_pvalue(s):
    """Cross-fit внутри префикса: модель не видит ни будущего, ни свой же таргет."""
    ctrl = (s['group'] == 'control').to_numpy()
    if ctrl.sum() < 300:
        return None
    feats = pd.DataFrame({
        'pre_revenue': s['pre_revenue'].to_numpy(),
        'state_code': s['customer_state'].astype('category').cat.codes.to_numpy(),
    })
    y_adj, _, _ = crossfit_ml_cuped(feats, s['post_revenue'], ctrl,
                                    n_folds=3, seed=42)
    return welch_pvalue(y_adj, s['group'])

def apply_cuped(y: pd.Series, x: pd.Series, theta: float | None = None,
                mean_x: float | None = None, hist_mask: pd.Series | None = None):
    """Классический CUPED: убираем из метрики часть, объяснимую до-периодом.
    """
    if hist_mask is not None:
        y_fit, x_fit = y[hist_mask], x[hist_mask]
    else:
        y_fit, x_fit = y, x

    if theta is None:
        theta = np.cov(y_fit, x_fit, ddof=1)[0, 1] / x_fit.var(ddof=1)
    if mean_x is None:
        mean_x = x_fit.mean()

    return y - theta * (x - mean_x), theta

def calc_required_n(var, effect, alpha=0.05, power=0.8, ratio=0.5):
    """Размер каждой группы для двухвыборочного теста."""
    z_alpha = stats.norm.ppf(1 - alpha / 2)
    z_beta = stats.norm.ppf(power)
    n_total = (z_alpha + z_beta) ** 2 * var * (1 / ratio + 1 / (1 - ratio)) / effect ** 2
    n_per_group = n_total * ratio
    return int(np.ceil(n_per_group))

def two_sample_summary(y: pd.Series, group: pd.Series, alpha: float = 0.05) -> dict:
    """Welch t-test: эффект, SE, доверительный интервал, p-value, дисперсия."""
    c = y[group == "control"]
    t = y[group == "treatment"]
    n_c, n_t = len(c), len(t)
    var_c, var_t = c.var(ddof=1), t.var(ddof=1)
    effect = t.mean() - c.mean()
    se = np.sqrt(var_t / n_t + var_c / n_c)
    res = stats.ttest_ind(t, c, equal_var=False)
    crit = stats.t.ppf(1 - alpha / 2, res.df)
    pooled_var = ((n_c - 1) * var_c + (n_t - 1) * var_t) / (n_c + n_t - 2)
    return {
        "effect": float(effect),
        "se": float(se),
        "ci_low": float(effect - crit * se),
        "ci_high": float(effect + crit * se),
        "p_value": float(res.pvalue),
        "metric_variance": float(pooled_var),
    }


def stratified_test(y: pd.Series, group: pd.Series, strata: pd.Series,
                    alpha: float = 0.05):
    """Пост-стратифицированный тест: взвешенная сумма эффектов внутри страт."""
    df = pd.DataFrame({"y": y, "group": group, "stratum": strata})
    rows = []
    for name, part in df.groupby("stratum"):
        c = part.loc[part["group"] == "control", "y"]
        t = part.loc[part["group"] == "treatment", "y"]
        if len(c) < 2 or len(t) < 2:
            continue
        rows.append({
            "stratum": name,
            "n_control": len(c),
            "n_treatment": len(t),
            "mean_control": c.mean(),
            "mean_treatment": t.mean(),
            "var_control": c.var(ddof=1),
            "var_treatment": t.var(ddof=1),
        })
    per_stratum = pd.DataFrame(rows).set_index("stratum")
    n_c = per_stratum["n_control"]
    n_t = per_stratum["n_treatment"]
    n_total = n_c.sum() + n_t.sum()
    w = (n_c + n_t) / n_total
    diff = per_stratum["mean_treatment"] - per_stratum["mean_control"]
    var_diff = per_stratum["var_treatment"] / n_t + per_stratum["var_control"] / n_c
    effect = float((w * diff).sum())
    se = float(np.sqrt((w ** 2 * var_diff).sum()))
    z = effect / se
    p_value = float(2 * stats.norm.sf(abs(z)))
    half = stats.norm.ppf(1 - alpha / 2) * se
    ss = ((n_c - 1) * per_stratum["var_control"]
          + (n_t - 1) * per_stratum["var_treatment"]).sum()
    within_var = float(ss / (n_total - 2 * len(per_stratum)))
    result = {
        "effect": effect,
        "se": float(se),
        "ci_low": effect - half,
        "ci_high": effect + half,
        "p_value": p_value,
        "metric_variance": within_var,
    }
    return result, per_stratum


def welch_pvalue(y: pd.Series, group: pd.Series) -> float:
    c = y[group == 'control']
    t = y[group == 'treatment']
    return float(stats.ttest_ind(t, c, equal_var=False).pvalue)


def obf_threshold(t_frac: float, alpha: float = 0.05) -> float:
    """Граница O'Brien-Fleming"""
    t = np.clip(t_frac, 1e-9, 1.0)
    z = stats.norm.ppf(1 - alpha / 2) / np.sqrt(t)
    return float(2 * stats.norm.sf(z))


def shuffle_arrival(df: pd.DataFrame, seed: int = 42) -> pd.DataFrame:
    """Имитируем случайный приход пользователей во времени."""
    return df.sample(frac=1, random_state=seed).reset_index(drop=True)


def simulate_sequential_test(df_sim, methods: dict, step=1000, start=None,
                             N_max=None, alpha=0.05, threshold_fn=obf_threshold,
                             effect_fn=None):
    """
    methods   : {'имя': fn(subset) -> p_value}
    effect_fn : fn(subset) -> lift, для графика эффекта
    """
    N = N_max or len(df_sim)
    first = start or step
    checkpoints = np.arange(first, min(N, len(df_sim)) + 1, step)
    rows = []
    for n in checkpoints:
        subset = df_sim.iloc[:n]
        thr = threshold_fn(n / N, alpha)
        row = {'users': n, 'threshold': thr}
        for name, fn in methods.items():
            p = fn(subset)
            row[f'p_{name}'] = p
            row[f'sig_{name}'] = (p is not None) and (p < thr)
        if effect_fn is not None:
            row['lift'] = effect_fn(subset)
        rows.append(row)
    return pd.DataFrame(rows)

def make_quantile_strata(df: pd.DataFrame, n_bins: int = 10) -> pd.Series:
    pre = df['pre_revenue'].values
    strata = np.empty(len(df), dtype=object)
    zero_mask = pre == 0
    strata[zero_mask] = 'S0_zero'
    if (~zero_mask).sum() > 0:
        nz = pre[~zero_mask]
        edges = np.unique(np.quantile(nz, np.linspace(0, 1, n_bins + 1)[1:-1]))
        idx = np.digitize(nz, edges, right=False)
        strata[~zero_mask] = np.array([f'S{i+1:02d}' for i in idx])
    return pd.Series(strata, index=df.index, name='stratum')

def crossfit_ml_cuped(features: pd.DataFrame, y: pd.Series,
                      control_mask: np.ndarray, n_folds: int = 5,
                      seed: int = 42, model_params: dict | None = None):
    """ML-CUPED без утечки: каждое предсказание out-of-fold.

    Модель учится только на контроле train-фолда,
    предсказывает на всём val-фолде.
    """
    params = {
        "learning_rate": 0.05,
        "max_iter": 300,
        "max_depth": 6,
        "min_samples_leaf": 50,
        "l2_regularization": 1.0,
        "random_state": seed,
    }
    if model_params:
        params.update(model_params)

    cat_mask = np.array([False, True])
    oof = np.zeros(len(y))
    kf = KFold(n_splits=n_folds, shuffle=True, random_state=seed)

    for train_idx, val_idx in kf.split(features):
        fit_idx = train_idx[control_mask[train_idx]]
        model = HistGradientBoostingRegressor(categorical_features=cat_mask, **params)
        model.fit(features.iloc[fit_idx], y.iloc[fit_idx])
        oof[val_idx] = model.predict(features.iloc[val_idx])

    y_adj = pd.Series(y.to_numpy() - oof + oof.mean(), index=y.index)
    corr = float(np.corrcoef(y.to_numpy(), oof)[0, 1])
    return y_adj, oof, {"corr_y_oof": corr, "expected_var_reduction": corr ** 2}
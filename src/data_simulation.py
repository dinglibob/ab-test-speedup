# src/data_simulation.py
import numpy as np
import pandas as pd
from typing import Tuple


def generate_pre_revenue(
    post_revenue: pd.Series,
    target_correlation: float = 0.55,
    seed: int = 42,
) -> pd.Series:
    """Generate synthetic pre-experiment revenue with a controlled Pearson correlation to post_revenue.

    Model: X = Y + noise, where noise ~ N(0, sigma_noise).
    To achieve Corr(X, Y) = r:
        Var(noise) = Var(Y) * (1 - r^2) / r^2
    """
    if not 0 < target_correlation < 1:
        raise ValueError("target_correlation must be strictly between 0 and 1")

    rng = np.random.default_rng(seed)
    var_y = post_revenue.var(ddof=1)
    r2 = target_correlation ** 2
    sigma_noise = np.sqrt(var_y * (1 - r2) / r2)

    noise = rng.normal(loc=0.0, scale=sigma_noise, size=len(post_revenue))
    pre_revenue = (post_revenue.values + noise).clip(min=0.0)

    return pd.Series(pre_revenue, index=post_revenue.index, name="pre_revenue")


def randomize_users(
    index: pd.Index,
    seed: int = 42,
    treatment_share: float = 0.5,
) -> pd.Series:
    """Assign each user to 'control' or 'treatment' group."""
    rng = np.random.default_rng(seed)
    groups = rng.choice(
        ["control", "treatment"],
        size=len(index),
        p=[1 - treatment_share, treatment_share],
    )
    return pd.Series(groups, index=index, name="group")


def inject_treatment_effect(
    post_revenue: pd.Series,
    groups: pd.Series,
    effect_size: float = 0.05,
) -> pd.Series:
    """Multiply post_revenue by (1 + effect_size) for users in the treatment group."""
    adjusted = post_revenue.copy()
    mask = groups == "treatment"
    adjusted.loc[mask] = adjusted.loc[mask] * (1 + effect_size)
    return adjusted


def generate_ab_dataset(
    total_purchase_amount: pd.Series,
    customer_state: pd.Series,
    target_correlation: float = 0.55,
    effect_size: float = 0.05,
    seed: int = 42,
    verbose: bool = True,
) -> pd.DataFrame:
    """
    Build the full A/B test dataset ready for analysis.
    """
    post_revenue = total_purchase_amount.rename("post_revenue")
    pre_revenue = generate_pre_revenue(post_revenue, target_correlation, seed)
    groups = randomize_users(post_revenue.index, seed=seed)
    post_revenue = inject_treatment_effect(post_revenue, groups, effect_size)

    if verbose:
        actual_corr = pre_revenue.corr(post_revenue)
        print(f"Target Pearson correlation: {target_correlation:.2f}")
        print(f"Actual Pearson correlation (after clipping): {actual_corr:.2f}")
        print(f"Injected treatment effect: +{effect_size * 100:.0f}%")
        print(f"Group sizes:\n{groups.value_counts().to_string()}")

    df = pd.DataFrame({
        "customer_unique_id": post_revenue.index,
        "customer_state": customer_state.values,
        "pre_revenue": pre_revenue.values,
        "post_revenue": post_revenue.values,
        "group": groups.values,
    })
    return df
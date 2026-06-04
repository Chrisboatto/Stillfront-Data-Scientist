
"""
Part 3: A/B Test Analysis (Python)
==================================

Analyze creative A/B test results
"""

import pandas as pd
import numpy as np
from scipy import stats
from typing import Dict


# ==============================================================================
# Question 3.1: Load A/B Test Data
# ==============================================================================

def load_ab_test_data() -> pd.DataFrame:
    """
    Load creative_ab_test_results.csv and return a DataFrame.

    Returns:
        pd.DataFrame: A/B test results with columns including:
            - creative_id: Creative name
            - impressions, clicks, installs
            - spend, revenue_d7
            - ctr, roas_d7
    """
    return pd.read_csv("creative_ab_test_results.csv")


# ==============================================================================
# Question 3.2: Best Creative by ROAS
# ==============================================================================

def get_best_creative_by_roas(df: pd.DataFrame) -> str:
    """
    Find the creative with highest ROAS.

    Args:
        df: A/B test DataFrame

    Returns:
        str: Creative ID with highest roas_d7
    """
    best_row = df.loc[df['roas_d7'].idxmax()]
    return str(best_row['creative_id'])


# ==============================================================================
# Question 3.3: Worst Creative by ROAS
# ==============================================================================

def get_worst_creative_by_roas(df: pd.DataFrame) -> str:
    """
    Find the creative with lowest ROAS.

    Args:
        df: A/B test DataFrame

    Returns:
        str: Creative ID with lowest roas_d7
    """
    worst_row = df.loc[df['roas_d7'].idxmin()]
    return str(worst_row['creative_id'])


# ==============================================================================
# Question 3.4: CTR Lift
# ==============================================================================

def calculate_ctr_lift(df: pd.DataFrame, creative_a: str, creative_b: str) -> float:
    """
    Calculate the percentage lift in CTR from creative_a to creative_b.
    Formula: (CTR_B - CTR_A) / CTR_A

    Args:
        df: A/B test DataFrame
        creative_a: ID of baseline creative
        creative_b: ID of variant creative

    Returns:
        float: CTR lift as a decimal (e.g. 0.15 for 15% lift)
    """
    ctr_a = df.loc[df['creative_id'] == creative_a, 'ctr'].values[0]
    ctr_b = df.loc[df['creative_id'] == creative_b, 'ctr'].values[0]
    
    if ctr_a == 0:
        return 0.0
    return float((ctr_b - ctr_a) / ctr_a)


# ==============================================================================
# Question 3.5: Statistical Significance of CTR Lift
# ==============================================================================

def check_ctr_significance(df: pd.DataFrame, creative_a: str, creative_b: str, alpha: float = 0.05) -> Dict:
    """
    Perform a two-sample Z-test for proportions to determine if the difference
    in CTR between creative_a and creative_b is statistically significant.

    Args:
        df: A/B test DataFrame
        creative_a: ID of baseline creative
        creative_b: ID of variant creative
        alpha: Significance level (default 0.05)

    Returns:
        Dict with keys:
            - 'z_stat': Calculated Z-statistic (float)
            - 'p_value': Two-tailed p-value (float)
            - 'significant': True if p_value < alpha, else False (bool)
    """
    row_a = df[df['creative_id'] == creative_a].iloc[0]
    row_b = df[df['creative_id'] == creative_b].iloc[0]
    
    clicks_a, impr_a = row_a['clicks'], row_a['impressions']
    clicks_b, impr_b = row_b['clicks'], row_b['impressions']
    
    p_a = clicks_a / impr_a
    p_b = clicks_b / impr_b
    
    # Calculate pooled conversion proportion
    p_pooled = (clicks_a + clicks_b) / (impr_a + impr_b)
    
    # Calculate Standard Error (SE) for proportions
    se = np.sqrt(p_pooled * (1 - p_pooled) * (1/impr_a + 1/impr_b))
    
    if se == 0:
        z_stat = 0.0
        p_val = 1.0
    else:
        z_stat = (p_b - p_a) / se
        # Compute two-tailed p-value from standard normal survival function
        p_val = 2 * (1 - stats.norm.cdf(abs(z_stat)))
        
    return {
        "z_stat": float(z_stat),
        "p_value": float(p_val),
        "significant": bool(p_val < alpha)
    }


# ==============================================================================
# Run this file directly to test your implementations
# ==============================================================================

if __name__ == "__main__":
    print("=" * 60)
    print("PART 3: A/B TEST ANALYSIS")
    print("=" * 60)

    print("\n3.1 Load A/B Test Data")
    print("-" * 40)
    try:
        df = load_ab_test_data()
        print(f"Loaded {len(df)} rows, {len(df.columns)} columns")
        print(f"Creatives: {', '.join(df['creative_id'].tolist())}")
    except Exception as e:
        print(f"Error: {e}")
        df = None

    if df is not None:
        print("\n3.2 Best Creative by ROAS")
        print("-" * 40)
        try:
            best = get_best_creative_by_roas(df)
            print(f"Best creative: {best}")
        except Exception as e:
            print(f"Error: {e}")

        print("\n3.3 Worst Creative by ROAS")
        print("-" * 40)
        try:
            worst = get_worst_creative_by_roas(df)
            print(f"Worst creative: {worst}")
        except Exception as e:
            print(f"Error: {e}")

        print("\n3.4 CTR Lift")
        print("-" * 40)
        try:
            creatives = df['creative_id'].tolist()
            a, b = creatives[0], creatives[1]
            result = calculate_ctr_lift(df, a, b)
            print(f"CTR lift of {b} over {a}: {result:.4f} ({result*100:.2f}%)")
        except Exception as e:
            print(f"Error: {e}")

        print("\n3.5 Statistical Significance of CTR Lift")
        print("-" * 40)
        try:
            creatives = df['creative_id'].tolist()
            a, b = creatives[0], creatives[1]
            result = check_ctr_significance(df, a, b)
            print(f"z-stat: {result['z_stat']:.4f}")
            print(f"p-value: {result['p_value']:.4f}")
            print(f"Significant (p < 0.05): {result['significant']}")
        except Exception as e:
            print(f"Error: {e}")

    print("\n" + "=" * 60)
    print("RUNNING TESTS")
    print("=" * 60 + "\n")

    import sys
    import os
    import pytest

    class ResultCollector:
        def __init__(self):
            self.results = []

        def pytest_runtest_logreport(self, report):
            if report.when == 'call':
                self.results.append((report.nodeid, report.outcome))

    collector = ResultCollector()
    with open(os.devnull, 'w') as devnull:
        old_stdout = sys.stdout
        sys.stdout = devnull
        pytest.main(['test.py::TestPart3ABTesting', '--tb=no', '-q'], plugins=[collector])
        sys.stdout = old_stdout

    for nodeid, outcome in collector.results:
        test_name = nodeid.split('::')[-1]
        print(f"  {test_name}: {outcome.upper()}")

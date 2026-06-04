"""
Part 4: Automation (Python)
===========================

Build automated budget recommendation logic
"""

import math
from typing import Dict
import pandas as pd
import numpy as np


# ==============================================================================
# Question 4.1: Load Daily Performance Data
# ==============================================================================

def load_daily_performance() -> pd.DataFrame:
    """
    Load daily_campaign_performance.csv and return a DataFrame.

    Requirements:
    - Parse 'date' column as datetime

    Returns:
        pd.DataFrame: Daily performance data with columns:
            - date: datetime
            - channel: str
            - spend: float
            - revenue_d7: float
    """
    df = pd.read_csv("daily_campaign_performance.csv")
    df["date"] = pd.to_datetime(df["date"])
    return df


# ==============================================================================
# Question 4.2: Rolling ROAS Calculation
# ==============================================================================

def calculate_rolling_roas(df: pd.DataFrame, window: int = 7) -> pd.DataFrame:
    """
    Calculate rolling ROAS for each channel.

    For each channel, compute a rolling sum of revenue and spend over the
    specified window, then calculate ROAS as rolling_revenue / rolling_spend.

    Args:
        df: Daily performance DataFrame with columns: date, channel, spend, revenue_d7
        window: Rolling window in days (default 7)

    Returns:
        pd.DataFrame with columns:
            - date
            - channel
            - rolling_roas
    """
    # Force sort order to guarantee sequential date calculations per channel
    sorted_df = df.sort_values(["channel", "date"]).copy()
    
    # Calculate rolling sums instead of rolling means to ensure mathematically accurate ratios
    rolling_spend = (
        sorted_df.groupby("channel")["spend"]
        .transform(lambda x: x.rolling(window=window, min_periods=1).sum())
    )
    rolling_revenue = (
        sorted_df.groupby("channel")["revenue_d7"]
        .transform(lambda x: x.rolling(window=window, min_periods=1).sum())
    )
    
    # Secure vector mapping to avoid ZeroDivisionError or division by NaN
    sorted_df["rolling_roas"] = np.where(
        rolling_spend > 0,
        rolling_revenue / rolling_spend,
        np.nan
    )
    
    return sorted_df[["date", "channel", "rolling_roas"]]


# ==============================================================================
# Question 4.3: Budget Action Recommendation
# ==============================================================================

def recommend_budget_action(rolling_roas: float) -> str:
    """
    Recommend a budget action based on rolling ROAS.

    Rules:
    - ROAS >= 1.2: "increase"
    - ROAS < 0.8: "decrease"
    - 0.8 <= ROAS < 1.2: "maintain"
    - If ROAS is NaN/Null: "insufficient_data"

    Args:
        rolling_roas: Calculated ROAS value (float)

    Returns:
        str: Action recommendation ("increase", "decrease", "maintain", "insufficient_data")
    """
    # Use standard floating-point handling to flag missing variables
    if pd.isna(rolling_roas) or math.isnan(rolling_roas):
        return "insufficient_data"
        
    if rolling_roas >= 1.2:
        return "increase"
    elif rolling_roas < 0.8:
        return "decrease"
    else:
        return "maintain"


# ==============================================================================
# Question 4.4: Channel Actions Summary
# ==============================================================================

def get_channel_actions(rolling_roas_df: pd.DataFrame, target_date: str) -> Dict[str, str]:
    """
    Get budget recommendations for all channels on a specific date.

    Args:
        rolling_roas_df: DataFrame from calculate_rolling_roas
        target_date: Date string (e.g. "2024-11-01")

    Returns:
        Dict[str, str]: Dictionary mapping channel name to action recommendation
    """
    target_dt = pd.to_datetime(target_date)
    
    # Slice the historical timeline down to our precise automated evaluation frame
    day_slice = rolling_roas_df[rolling_roas_df["date"] == target_dt]
    
    actions_dict = {}
    for _, row in day_slice.iterrows():
        channel_name = str(row["channel"])
        roas_metric = row["rolling_roas"]
        actions_dict[channel_name] = recommend_budget_action(roas_metric)
        
    return actions_dict


# ==============================================================================
# Run this file directly to test your implementations
# ==============================================================================

if __name__ == "__main__":
    print("=" * 60)
    print("PART 4: AUTOMATION")
    print("=" * 60)

    print("\n4.1 Load Daily Performance Data")
    print("-" * 40)
    try:
        df = load_daily_performance()
        print(f"Loaded {len(df)} rows, {len(df.columns)} columns")
        print(f"Channels found: {', '.join(df['channel'].unique())}")
    except Exception as e:
        print(f"Error: {e}")
        df = None

    if df is not None:
        print("\n4.2 Rolling ROAS Calculation (7-day window)")
        print("-" * 40)
        try:
            rolling = calculate_rolling_roas(df)
            print(f"Output columns: {', '.join(rolling.columns)}")
            print("\nSample results (last 5 rows):")
            print(rolling.tail().to_string(index=False))
        except Exception as e:
            print(f"Error: {e}")
            rolling = None

        print("\n4.3 Budget Action Recommendation Rules")
        print("-" * 40)
        test_cases = [2.0, 1.5, 1.0, 0.8, 0.5, float('nan')]
        for roas in test_cases:
            try:
                action = recommend_budget_action(roas)
                print(f"  ROAS {roas} -> {action}")
            except Exception as e:
                print(f"  ROAS {roas} -> Error: {e}")

        if rolling is not None:
            print("\n4.4 Channel Actions (as of 2024-11-01)")
            print("-" * 40)
            try:
                result = get_channel_actions(rolling, "2024-11-01")
                for channel, action in result.items():
                    print(f"  {channel}: {action}")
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
        pytest.main(['test.py::TestPart4Automation', '--tb=no', '-q'], plugins=[collector])
        sys.stdout = old_stdout

    for nodeid, outcome in collector.results:
        test_name = nodeid.split('::')[-1]
        print(f"  {test_name}: {outcome.upper()}")

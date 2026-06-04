"""
Public Tests for Take-Home Assessment
=====================================

Run these tests to validate your implementation:
    pytest test.py -v

These are BASIC tests to check your functions work.
The actual grading uses additional hidden tests.
"""

import pytest
import pandas as pd
import numpy as np

from helpers import execute_sql
from part1_data_analysis import (
    get_installs_by_country_sql,
    get_event_summary_sql,
    get_d7_channel_metrics_sql,
)
from part2_modelling import (
    load_user_data,
    prepare_features,
    train_model,
    evaluate_model,
)
from part3_ab_testing import (
    load_ab_test_data,
    get_best_creative_by_roas,
    get_worst_creative_by_roas,
    calculate_ctr_lift,
    check_ctr_significance,
)
from part4_automation import (
    load_daily_performance,
    calculate_rolling_roas,
    recommend_budget_action,
    get_channel_actions,
)


class TestPart1DataAnalysisSQL:
    """Part 1: Data Analysis (SQL)"""

    def test_installs_by_country_has_columns(self):
        """Check that result has required columns"""
        result = execute_sql(get_installs_by_country_sql())
        assert 'country' in result.columns, "Missing column: country"
        assert 'install_count' in result.columns, "Missing column: install_count"

    def test_installs_by_country_has_data(self):
        """Check that result has expected countries"""
        result = execute_sql(get_installs_by_country_sql())
        assert len(result) == 8, "Expected 8 countries"
        assert result['install_count'].sum() == 5000, "Total should be 5000"

    def test_event_summary_has_columns(self):
        """Check that result has required columns"""
        result = execute_sql(get_event_summary_sql())
        required = ['event_type', 'event_count', 'total_value', 'unique_users']
        for col in required:
            assert col in result.columns, f"Missing column: {col}"

    def test_event_summary_has_event_types(self):
        """Check that result has both event types"""
        result = execute_sql(get_event_summary_sql())
        event_types = set(result['event_type'].tolist())
        assert 'session' in event_types, "Missing event_type: session"
        assert 'purchase' in event_types, "Missing event_type: purchase"

    def test_d7_channel_metrics_has_columns(self):
        """Check that result has required columns"""
        result = execute_sql(get_d7_channel_metrics_sql())
        required = ['channel', 'total_users', 'total_cost', 'd7_revenue',
                    'd7_retention_rate', 'roas_d7']
        for col in required:
            assert col in result.columns, f"Missing column: {col}"

    def test_d7_channel_metrics_channel_count(self):
        """Check that we have the expected number of channels"""
        result = execute_sql(get_d7_channel_metrics_sql())
        assert len(result) == 6, "Expected 6 channels"


class TestPart2Modelling:
    """Part 2: Predictive Modelling (Python)"""

    def test_load_user_data_has_required_columns(self):
        """Check that required columns exist"""
        df = load_user_data()
        required = ['user_id', 'channel', 'country', 'platform', 'cpi',
                    'd7_retained', 'd90_revenue']
        for col in required:
            assert col in df.columns, f"Missing column: {col}"

    def test_load_user_data_row_count(self):
        """Check approximate row count"""
        df = load_user_data()
        assert len(df) > 4000, "Expected ~5000 rows"
        assert len(df) < 6000, "Expected ~5000 rows"

    def test_prepare_features_returns_tuple(self):
        """Check that prepare_features returns X, y tuple"""
        df = load_user_data()
        result = prepare_features(df)
        assert isinstance(result, tuple), "Should return a tuple"
        assert len(result) == 2, "Should return (X, y)"

    def test_prepare_features_shapes(self):
        """Check that X and y have compatible shapes"""
        df = load_user_data()
        X, y = prepare_features(df)
        assert len(X) == len(y), "X and y should have same length"
        assert len(X) > 0, "Should have data"

    def test_prepare_features_no_leakage(self):
        """Check that X doesn't contain post-install features"""
        df = load_user_data()
        X, y = prepare_features(df)
        forbidden = ['d7_revenue', 'd30_revenue', 'd90_revenue',
                     'sessions_d7', 'playtime_mins_d7', 'd7_retained']
        for col in X.columns:
            for f in forbidden:
                assert f not in col.lower(), f"Potential data leakage: {col}"

    def test_train_model_has_predict(self):
        """Check that trained model has predict method"""
        df = load_user_data()
        X, y = prepare_features(df)
        model = train_model(X, y)
        assert hasattr(model, 'predict'), "Model should have predict method"

    def test_evaluate_model_returns_metrics(self):
        """Check that evaluate_model returns expected metrics"""
        df = load_user_data()
        X, y = prepare_features(df)

        # Simple train/test split
        split = int(len(X) * 0.8)
        X_train, X_test = X[:split], X[split:]
        y_train, y_test = y[:split], y[split:]

        model = train_model(X_train, y_train)
        metrics = evaluate_model(model, X_test, y_test)

        assert 'rmse' in metrics, "Should have 'rmse'"
        assert 'mae' in metrics, "Should have 'mae'"
        assert 'r2' in metrics, "Should have 'r2'"


class TestPart3ABTest:
    """Part 3: A/B Test Analysis (Python)"""

    def test_load_ab_test_data_has_rows(self):
        """Check that we have 5 creatives"""
        df = load_ab_test_data()
        assert len(df) == 5, "Expected 5 creatives"

    def test_best_worst_creative_different(self):
        """Check that best and worst are different"""
        df = load_ab_test_data()
        best = get_best_creative_by_roas(df)
        worst = get_worst_creative_by_roas(df)
        assert best != worst, "Best and worst should be different"

    def test_calculate_ctr_lift_returns_number(self):
        """Check that calculate_ctr_lift returns a number"""
        df = load_ab_test_data()
        creatives = df['creative_id'].tolist()
        result = calculate_ctr_lift(df, creatives[0], creatives[1])
        assert isinstance(result, (int, float)), "Should return a number"

    def check_ctr_significance_returns_dict(self):
        """Check that check_ctr_significance returns a dict with required keys"""
        df = load_ab_test_data()
        creatives = df['creative_id'].tolist()
        result = check_ctr_significance(df, creatives[0], creatives[1])
        assert isinstance(result, dict), "Should return a dict"
        assert 'z_stat' in result, "Missing key: z_stat"
        assert 'p_value' in result, "Missing key: p_value"
        assert 'significant' in result, "Missing key: significant"

    def check_ctr_significance_values(self):
        """Check that significance result values are valid"""
        df = load_ab_test_data()
        creatives = df['creative_id'].tolist()
        result = check_ctr_significance(df, creatives[0], creatives[1])
        assert isinstance(result['z_stat'], (float, np.float64)), "z_stat should be a float or np.float64"
        assert 0 <= result['p_value'] <= 1, "p_value should be between 0 and 1"
        assert isinstance(result['significant'], (bool, np.bool_)), "significant should be a bool or np.bool_"


class TestPart4Automation:
    """Part 4: Automation (Python)"""

    def test_load_daily_performance_has_columns(self):
        """Check required columns"""
        df = load_daily_performance()
        required = ['date', 'channel', 'spend', 'revenue_d7']
        for col in required:
            assert col in df.columns, f"Missing column: {col}"

    def test_calculate_rolling_roas_has_columns(self):
        """Check required columns in result"""
        df = load_daily_performance()
        result = calculate_rolling_roas(df)
        required = ['date', 'channel', 'rolling_roas']
        for col in required:
            assert col in result.columns, f"Missing column: {col}"

    def test_recommend_budget_action_increase(self):
        """Check increase recommendation"""
        result = recommend_budget_action(2.0)
        assert result == "increase", "ROAS 2.0 should recommend increase"

    def test_recommend_budget_action_decrease(self):
        """Check decrease recommendation"""
        result = recommend_budget_action(0.5)
        assert result == "decrease", "ROAS 0.5 should recommend decrease"

    def test_recommend_budget_action_maintain(self):
        """Check maintain recommendation"""
        result = recommend_budget_action(1.0)
        assert result == "maintain", "ROAS 1.0 should recommend maintain"

    def test_recommend_budget_action_nan(self):
        """Check NaN handling"""
        result = recommend_budget_action(float('nan'))
        assert result == "insufficient_data", "NaN should return insufficient_data"

    def test_get_channel_actions_returns_all_channels(self):
        """Check that get_channel_actions returns actions for all channels"""
        df = load_daily_performance()
        rolling = calculate_rolling_roas(df)
        result = get_channel_actions(rolling, "2024-11-01")
        assert len(result) == 5, "Expected 5 paid channels"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])

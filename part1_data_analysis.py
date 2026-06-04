"""
Part 1: Data Analysis (SQL)
===========================

Analyze user acquisition and engagement data using SQL queries.

Available tables:
- installs: User install data
    - user_id, install_date, channel, campaign_id, creative_id, country, platform, cpi

- user_events: Individual user events (sessions and purchases)
    - user_id, event_date, event_type ('session' or 'purchase'), event_value
"""

from helpers import execute_sql

# ==============================================================================
# Question 1.1: User Counts from Installs Table
# ==============================================================================

def get_installs_by_country_sql() -> str:
    """
    Write a SQL query to count installs by country.

    Table: installs

    Required output columns:
    - country: country code
    - install_count

    Sort by install_count descending.

    Returns:
        str: SQL query string
    """
    return """
    SELECT 
        country, 
        COUNT(*) AS install_count
    FROM installs
    GROUP BY country
    ORDER BY install_count DESC;
    """


# ==============================================================================
# Question 1.2: Event Summary from User Events Table
# ==============================================================================

def get_event_summary_sql() -> str:
    """
    Write a SQL query to summarize user events.

    Table: user_events

    Required output columns:
    - event_type
    - event_count
    - total_value
    - unique_users

    Returns:
        str: SQL query string
    """
    return """
    SELECT 
        event_type,
        COUNT(*) AS event_count,
        SUM(event_value) AS total_value,
        COUNT(DISTINCT user_id) AS unique_users
    FROM user_events
    GROUP BY event_type;
    """


# ==============================================================================
# Question 1.3: D7 Channel Metrics (JOIN + Cohort Analysis)
# ==============================================================================

def get_d7_channel_metrics_sql() -> str:
    """
    Write a SQL query to calculate D7 metrics by channel.

    You can assume all users in the dataset are at least 7 days old.

    Tables: installs, user_events

    Required output columns:
    - channel
    - total_users
    - total_cost
    - d7_revenue: sum of purchase event_value where event_date <= install_date + 7 days
    - d7_retention_rate: % of users with a session on or after day 7 (0-100 scale)
    - roas_d7

    Sort by total_users descending.

    Returns:
        str: SQL query string
    """
    return """
    WITH user_base AS (
        SELECT channel, user_id, install_date, cpi FROM installs
    ),
    user_d7_revenue AS (
        SELECT 
            i.user_id,
            COALESCE(SUM(e.event_value), 0.0) AS d7_rev
        FROM installs i
        LEFT JOIN user_events e 
            ON i.user_id = e.user_id 
            AND e.event_type = 'purchase'
            AND CAST(e.event_date AS DATE) <= CAST(i.install_date AS DATE) + INTERVAL 7 DAYS
        GROUP BY i.user_id
    ),
    user_d7_retention AS (
        SELECT 
            i.user_id,
            MAX(CASE WHEN e.event_type = 'session' AND CAST(e.event_date AS DATE) >= CAST(i.install_date AS DATE) + INTERVAL 7 DAYS THEN 1 ELSE 0 END) AS retained_d7
        FROM installs i
        LEFT JOIN user_events e ON i.user_id = e.user_id
        GROUP BY i.user_id
    )
    SELECT 
        ub.channel,
        COUNT(DISTINCT ub.user_id) AS total_users,
        SUM(ub.cpi) AS total_cost,
        SUM(r.d7_rev) AS d7_revenue,
        (SUM(ret.retained_d7) * 100.0) / COUNT(DISTINCT ub.user_id) AS d7_retention_rate,
        CASE 
            WHEN SUM(ub.cpi) > 0 THEN SUM(r.d7_rev) / SUM(ub.cpi)
            ELSE 0.0 
        END AS roas_d7
    FROM user_base ub
    JOIN user_d7_revenue r ON ub.user_id = r.user_id
    JOIN user_d7_retention ret ON ub.user_id = ret.user_id
    GROUP BY ub.channel
    ORDER BY total_users DESC;
    """


# ==============================================================================
# Run this file directly to test your implementations
# ==============================================================================

if __name__ == "__main__":
    print("=" * 60)
    print("PART 1: DATA ANALYSIS (SQL)")
    print("=" * 60)

    print("\n1.1 Installs by Country")
    print("-" * 40)
    try:
        result = execute_sql(get_installs_by_country_sql())
        print(result.to_string(index=False))
    except Exception as e:
        print(f"Error: {e}")

    print("\n1.2 Event Summary")
    print("-" * 40)
    try:
        result = execute_sql(get_event_summary_sql())
        print(result.to_string(index=False))
    except Exception as e:
        print(f"Error: {e}")

    print("\n1.3 D7 Channel Metrics (Cohort Analysis)")
    print("-" * 40)
    try:
        result = execute_sql(get_d7_channel_metrics_sql())
        print(result.to_string(index=False))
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
        pytest.main(['test.py::TestPart1DataAnalysisSQL', '--tb=no', '-q'], plugins=[collector])
        sys.stdout = old_stdout

    for nodeid, outcome in collector.results:
        test_name = nodeid.split('::')[-1]
        print(f"  {test_name}: {outcome.upper()}")
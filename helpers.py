"""
Database Connection and SQL Execution Helpers
==============================================

This module provides the database connection and helper functions
for executing SQL queries. Do not modify this file.
"""

import duckdb
import pandas as pd
from typing import Dict


def get_connection() -> duckdb.DuckDBPyConnection:
    """
    Get a DuckDB connection with the CSV files loaded as tables.

    Tables available:
    - installs: User install data (user_id, install_date, channel, etc.)
    - user_events: Individual user events (user_id, event_date, event_type, event_value)
    - ab_test: creative_ab_test_results.csv
    - daily_performance: daily_campaign_performance.csv

    Returns:
        DuckDB connection object
    """
    conn = duckdb.connect(':memory:')

    # Load CSV files as tables
    conn.execute("""
        CREATE TABLE installs AS
        SELECT * FROM read_csv_auto('installs.csv')
    """)
    conn.execute("""
        CREATE TABLE user_events AS
        SELECT * FROM read_csv_auto('user_events.csv')
    """)
    conn.execute("""
        CREATE TABLE ab_test AS
        SELECT * FROM read_csv_auto('creative_ab_test_results.csv')
    """)
    conn.execute("""
        CREATE TABLE daily_performance AS
        SELECT * FROM read_csv_auto('daily_campaign_performance.csv')
    """)

    return conn


def execute_sql(query: str) -> pd.DataFrame:
    """Execute a SQL query and return results as DataFrame."""
    conn = get_connection()
    return conn.execute(query).df()

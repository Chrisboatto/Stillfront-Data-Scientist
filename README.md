# Data Scientist (Marketing) Take-Home Assessment

## Overview

This assessment evaluates your skills in:

- **SQL queries with DuckDB** (Part 1)
- **Predictive modeling with Python/scikit-learn** (Part 2)
- **A/B test analysis with pandas** (Part 3)
- **Building automation tools with pandas** (Part 4)

It should take ~2-3 hours to complete.

You may reference any documentation for syntax, but no AI coding tools are allowed.

## Getting Started

### 1. Set up environment

Using [uv](https://docs.astral.sh/uv/getting-started/installation/) (recommended):

```bash
# Install uv if you don't have it
curl -LsSf https://astral.sh/uv/install.sh | sh

# Create environment and install dependencies
uv sync

# Run tests
uv run pytest test.py -v
```

Or using pip:

```bash
pip install pandas numpy scipy scikit-learn pytest duckdb
```

### 2. Complete each part file

Open each part file and implement the functions marked with `# TODO`:

| File                     | Description                      |
|--------------------------|----------------------------------|
| `part1_data_analysis.py` | SQL queries for channel analysis |
| `part2_modeling.py`      | ML model for LTV prediction      |
| `part3_ab_testing.py`    | A/B test analysis                |
| `part4_automation.py`    | Budget automation logic          |

You may import any of the following packages: `pandas`, `numpy`, `scikit-learn`, `scipy`

### 3. Test your code

You can run each part file directly to see output and run tests:

```bash
uv run python part1_data_analysis.py
uv run python part2_modelling.py
uv run python part3_ab_testing.py
uv run python part4_automation.py
```

You should run the full test suite before submitting:

```bash
uv run pytest test.py -v
```

## Data Schemas

### installs.csv

| Column       | Type   | Description            |
|--------------|--------|------------------------|
| user_id      | string | Unique identifier      |
| install_date | date   | Install date           |
| channel      | string | Acquisition channel    |
| campaign_id  | string | Campaign identifier    |
| creative_id  | string | Creative identifier    |
| country      | string | 2-letter country code  |
| platform     | string | iOS or Android         |
| cpi          | float  | Cost per install (USD) |

### user_events.csv

| Column      | Type   | Description                           |
|-------------|--------|---------------------------------------|
| user_id     | string | User identifier                       |
| event_date  | date   | Date of event                         |
| event_type  | string | 'session' or 'purchase'               |
| event_value | float  | 1 for sessions, revenue for purchases |

### user_acquisition_data.csv (for Part 2)

| Column       | Type   | Description            |
|--------------|--------|------------------------|
| user_id      | string | Unique identifier      |
| install_date | date   | Install date           |
| channel      | string | Acquisition channel    |
| country      | string | 2-letter country code  |
| platform     | string | iOS or Android         |
| cpi          | float  | Cost per install (USD) |
| d7_retained  | int    | 1 if returned day 7    |
| d7_revenue   | float  | Revenue by day 7       |
| d90_revenue  | float  | Revenue by day 90      |

### creative_ab_test_results.csv

| Column      | Type   | Description        |
|-------------|--------|--------------------|
| creative_id | string | Creative name      |
| impressions | int    | Total impressions  |
| clicks      | int    | Total clicks       |
| spend       | float  | Total spend (USD)  |
| revenue_d7  | float  | D7 revenue         |
| ctr         | float  | Click-through rate |
| roas_d7     | float  | Return on ad spend |

### daily_campaign_performance.csv

| Column     | Type   | Description         |
|------------|--------|---------------------|
| date       | date   | Date                |
| channel    | string | Acquisition channel |
| spend      | float  | Daily spend (USD)   |
| revenue_d7 | float  | D7 revenue          |

## Submission

Submit all Python files:

- `part1_data_analysis.py`
- `part2_modeling.py`
- `part3_ab_testing.py`
- `part4_automation.py`

## Tips

- Read the docstrings carefully - they specify expected inputs and outputs
- Run tests frequently as you work
- If stuck on one question, move on and come back to it
- Code quality matters - use clear variable names

Good luck!

# Recap Intelligence 2.0

## Overview

OOP Grade Intelligence Dashboard — a Streamlit-based analytics platform for analyzing student performance data from Java OOP courses. Provides educators with insights into conceptual mastery, knowledge gaps, academic integrity issues (AI usage detection), and student readiness.

## Architecture

- **Language:** Python 3.12
- **Framework:** Streamlit (web dashboard)
- **Data Analysis:** Pandas, NumPy, SciPy, Scikit-learn
- **Visualization:** Plotly

## Project Structure

```
dashboard/
  app.py               # Main Streamlit entry point (4 tabs: Overview, Behavior, Curriculum, Predictive)
  analytics_engine.py  # Core analytics logic: risk detection, gap analysis, readiness prediction
  data_ingestion.py    # CSV loading and filename-based metadata extraction
  data_processing.py   # Data cleaning pipeline
  requirements.txt     # Python dependencies

data/
  4908/               # Class 4908 CSV grade reports
  4909/               # Class 4909 CSV grade reports
  4910/               # Class 4910 CSV grade reports
  49INT/              # International class CSV grade reports

docs/                 # Product requirement and design documents
```

## Running the App

The app runs via the "Start application" workflow:

```
python3 -m streamlit run dashboard/app.py --server.port 5000 --server.address 0.0.0.0 --server.headless true
```

## Key Features

1. **Overview Tab** — KPI metrics + conceptual mastery heatmap
2. **Behavior & Integrity Tab** — Duration vs Score scatter (AI suspect detection) + participation funnel
3. **Curriculum Insight Tab** — Historical score trends, knowledge gap analysis (Worksheet vs Quiz), cross-class benchmarks
4. **Predictive & Student Detail Tab** — Individual student risk prediction, growth velocity, readiness scoring

## Data Format

Data is auto-loaded from the `data/` folder. CSVs are named with metadata encoded in filenames (Class ID, Topic, Week, Activity Type). Manual CSV upload is also supported via the sidebar.

## Deployment

Configured for autoscale deployment on Replit. No database required — data is file-based (CSV).

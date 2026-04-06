"""
Data Processing Pipeline for Recap Intelligence 2.0
Handles cleaning, attempt resolution, normalization, and merging.
"""

import pandas as pd
import numpy as np


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Step 1: Clean raw data - convert types, remove invalid rows."""
    if df.empty:
        return df

    df = df.copy()

    # Convert Student_ID to string
    if "Student_ID" in df.columns:
        df["Student_ID"] = df["Student_ID"].astype(str).str.strip()
        df = df[df["Student_ID"].notna() & (df["Student_ID"] != "") & (df["Student_ID"] != "nan")]

    # Ensure numeric columns
    numeric_cols = ["Grade", "Normalized_Score", "Duration_sec", "Pace", "Week"]
    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    # Drop rows with no grade
    df = df.dropna(subset=["Normalized_Score"])

    # Fill missing Week values
    if "Week" in df.columns:
        df["Week"] = df["Week"].fillna(0).astype(int)

    return df


def resolve_attempts(df: pd.DataFrame) -> pd.DataFrame:
    """Step 2: Take maximum score per student per activity.
    If a student has multiple attempts, keep the best one."""
    if df.empty:
        return df

    group_cols = ["Student_ID", "Class_ID", "Activity_Type", "Topic", "Week"]
    existing_group_cols = [c for c in group_cols if c in df.columns]

    if not existing_group_cols:
        return df

    # For each group, keep the row with the highest Normalized_Score
    df = df.sort_values("Normalized_Score", ascending=False)
    df = df.drop_duplicates(subset=existing_group_cols, keep="first")

    return df


def build_master_table(df: pd.DataFrame) -> pd.DataFrame:
    """Step 5: Build the master merged table with all activities."""
    if df.empty:
        return df

    df = df.copy()

    # Ensure consistent data types
    if "Student_ID" in df.columns:
        df["Student_ID"] = df["Student_ID"].astype(str)
    if "Class_ID" in df.columns:
        df["Class_ID"] = df["Class_ID"].astype(str)

    # Sort by student, week, activity type
    sort_cols = [c for c in ["Student_ID", "Week", "Activity_Type"] if c in df.columns]
    if sort_cols:
        df = df.sort_values(sort_cols)

    return df.reset_index(drop=True)


def get_student_summary(master_df: pd.DataFrame) -> pd.DataFrame:
    """Create a per-student summary across all activities and weeks."""
    if master_df.empty:
        return pd.DataFrame()

    summary = master_df.groupby(["Student_ID", "Student_Name", "Class_ID"]).agg(
        Overall_Avg=("Normalized_Score", "mean"),
        Worksheet_Avg=("Normalized_Score", lambda x: x[master_df.loc[x.index, "Activity_Type"] == "Worksheet"].mean()),
        Quiz_Avg=("Normalized_Score", lambda x: x[master_df.loc[x.index, "Activity_Type"] == "Quiz"].mean()),
        Selfcheck_Avg=("Normalized_Score", lambda x: x[master_df.loc[x.index, "Activity_Type"] == "Self-check"].mean()),
        Finger_Avg=("Normalized_Score", lambda x: x[master_df.loc[x.index, "Activity_Type"] == "Finger Exercise"].mean()),
        Total_Activities=("Normalized_Score", "count"),
        Avg_Duration=("Duration_sec", "mean"),
        Weeks_Active=("Week", "nunique"),
    ).reset_index()

    return summary


def get_pivot_by_activity(master_df: pd.DataFrame, activity_type: str) -> pd.DataFrame:
    """Get a pivot table of scores for a specific activity type.
    Rows: Students, Columns: Weeks/Topics."""
    if master_df.empty:
        return pd.DataFrame()

    filtered = master_df[master_df["Activity_Type"] == activity_type]
    if filtered.empty:
        return pd.DataFrame()

    pivot = filtered.pivot_table(
        index=["Student_ID", "Student_Name", "Class_ID"],
        columns="Topic",
        values="Normalized_Score",
        aggfunc="max",
    )

    return pivot.reset_index()


def process_pipeline(raw_df: pd.DataFrame) -> pd.DataFrame:
    """Run the full processing pipeline."""
    df = clean_data(raw_df)
    df = resolve_attempts(df)
    df = build_master_table(df)
    return df

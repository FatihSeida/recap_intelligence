"""
Data Ingestion Module for Recap Intelligence 2.0
Handles auto-reading from data folder and manual CSV upload.
"""

import os
import re
import pandas as pd
import streamlit as st
from pathlib import Path


# Topic to Week mapping based on OOP curriculum
TOPIC_WEEK_MAP = {
    "intro oop": {"week": 1, "topic": "Intro OOP & Java Basic"},
    "java basic": {"week": 1, "topic": "Intro OOP & Java Basic"},
    "method": {"week": 2, "topic": "Method & Conditional Statements"},
    "conditional": {"week": 2, "topic": "Method & Conditional Statements"},
    "looping": {"week": 3, "topic": "Looping & Array"},
    "array": {"week": 3, "topic": "Looping & Array"},
    "oop paradigm": {"week": 4, "topic": "OOP Paradigm"},
    "access modifier": {"week": 5, "topic": "Access Modifier & Encapsulation"},
    "encapsulation": {"week": 5, "topic": "Access Modifier & Encapsulation"},
    "inheritance": {"week": 6, "topic": "Inheritance"},
    "polymorphism": {"week": 7, "topic": "Polymorphism"},
    "abstract": {"week": 8, "topic": "Abstract Class & Interface"},
    "interface": {"week": 8, "topic": "Abstract Class & Interface"},
    "exception": {"week": 9, "topic": "Exception Handling"},
    "collection": {"week": 10, "topic": "Collection Framework"},
    "generic": {"week": 11, "topic": "Generic & Iterator"},
    "iterator": {"week": 11, "topic": "Generic & Iterator"},
    "file handling": {"week": 12, "topic": "File Handling & I/O"},
    "i/o": {"week": 12, "topic": "File Handling & I/O"},
    "gui": {"week": 13, "topic": "GUI & Event Handling"},
    "event": {"week": 13, "topic": "GUI & Event Handling"},
    "multithreading": {"week": 14, "topic": "Multithreading"},
    "thread": {"week": 14, "topic": "Multithreading"},
    "database": {"week": 15, "topic": "Database Connectivity"},
    "jdbc": {"week": 15, "topic": "Database Connectivity"},
    "design pattern": {"week": 16, "topic": "Design Patterns"},
    "quiz 01": {"week": 2, "topic": "Quiz 01"},
    "quiz 02": {"week": 5, "topic": "Quiz 02"},
    "quiz 03": {"week": 8, "topic": "Quiz 03"},
    "quiz 04": {"week": 11, "topic": "Quiz 04"},
}

# Activity type patterns
ACTIVITY_PATTERNS = {
    "Worksheet": r"[Ww]orksheet",
    "Quiz": r"[Qq]uiz",
    "Self-check": r"[Ss]elf-check",
    "Self-review": r"[Ss]elf-review",
    "Finger Exercise": r"[Ff]inger[\s-][Ee]x[erc]{1,4}[ceris]{1,4}",
}


def extract_metadata_from_filename(filename: str) -> dict:
    """Extract class_id, activity_type, topic, and week from filename using regex."""
    metadata = {
        "class_id": None,
        "activity_type": None,
        "topic": None,
        "week": None,
        "raw_filename": filename,
    }

    # Extract class ID - pattern: SI-49-08, SI-49-09, SI-49-10, SI-49-INT
    class_match = re.search(r"SI-49-?([\w]+)", filename)
    if class_match:
        metadata["class_id"] = f"49{class_match.group(1).upper()}"

    # Extract activity type
    for activity, pattern in ACTIVITY_PATTERNS.items():
        if re.search(pattern, filename):
            metadata["activity_type"] = activity
            break

    # Extract topic and week by keyword matching
    filename_lower = filename.lower().replace("amp;", "&").replace("amp ", "& ")
    for keyword, info in TOPIC_WEEK_MAP.items():
        if keyword in filename_lower:
            metadata["topic"] = info["topic"]
            metadata["week"] = info["week"]
            break

    # Try to extract week from "Week XX" pattern
    week_match = re.search(r"[Ww]eek\s*(\d+)", filename)
    if week_match and metadata["week"] is None:
        metadata["week"] = int(week_match.group(1))

    return metadata


def parse_time_to_seconds(time_str: str) -> float:
    """Convert time string like '22 mins 24 secs' or '1 hour 2 mins' to seconds."""
    if pd.isna(time_str) or not isinstance(time_str, str):
        return 0.0

    total_seconds = 0.0
    time_str = time_str.strip().lower()

    # Extract hours
    hours_match = re.search(r"(\d+)\s*hours?", time_str)
    if hours_match:
        total_seconds += int(hours_match.group(1)) * 3600

    # Extract minutes
    mins_match = re.search(r"(\d+)\s*mins?", time_str)
    if mins_match:
        total_seconds += int(mins_match.group(1)) * 60

    # Extract seconds
    secs_match = re.search(r"(\d+)\s*secs?", time_str)
    if secs_match:
        total_seconds += int(secs_match.group(1))

    return total_seconds


def read_single_csv(filepath: str, metadata: dict) -> pd.DataFrame:
    """Read a single CSV file and attach metadata columns."""
    try:
        df = pd.read_csv(filepath, encoding="utf-8-sig")
    except Exception:
        try:
            df = pd.read_csv(filepath, encoding="latin-1")
        except Exception as e:
            st.warning(f"Could not read {filepath}: {e}")
            return pd.DataFrame()

    if df.empty or len(df) < 1:
        return pd.DataFrame()

    # Standardize column names
    df.columns = df.columns.str.strip()

    # Rename core columns
    col_map = {}
    for col in df.columns:
        col_lower = col.lower().strip()
        if col_lower == "last name":
            col_map[col] = "Last_Name"
        elif col_lower == "first name":
            col_map[col] = "First_Name"
        elif col_lower == "id number":
            col_map[col] = "Student_ID"
        elif col_lower == "email address":
            col_map[col] = "Email"
        elif col_lower == "state":
            col_map[col] = "State"
        elif col_lower == "started on":
            col_map[col] = "Started_On"
        elif col_lower == "completed":
            col_map[col] = "Completed"
        elif col_lower == "time taken":
            col_map[col] = "Time_Taken"
        elif "grade" in col_lower:
            col_map[col] = "Grade"

    df = df.rename(columns=col_map)

    # Filter only finished attempts
    if "State" in df.columns:
        df = df[df["State"].str.strip().str.lower() == "finished"]

    # Drop overall summary rows (e.g., "Overall average")
    if "Last_Name" in df.columns:
        df = df[df["Last_Name"].notna()]
        df = df[~df["Last_Name"].str.lower().str.contains("overall|average|total", na=False)]

    # Convert grade to numeric
    if "Grade" in df.columns:
        df["Grade"] = pd.to_numeric(df["Grade"], errors="coerce")

    # Parse time
    if "Time_Taken" in df.columns:
        df["Duration_sec"] = df["Time_Taken"].apply(parse_time_to_seconds)

    # Create full name
    if "First_Name" in df.columns and "Last_Name" in df.columns:
        df["Student_Name"] = df["First_Name"].fillna("") + " " + df["Last_Name"].fillna("")
        df["Student_Name"] = df["Student_Name"].str.strip()

    # Identify question columns and count them
    question_cols = [c for c in df.columns if re.match(r"Q\.\s*\d+", c)]
    for qcol in question_cols:
        df[qcol] = pd.to_numeric(df[qcol], errors="coerce")

    df["Num_Questions"] = len(question_cols)

    # Store question scores as a list for per-question analysis
    if question_cols:
        # Extract max score per question from column header
        q_max_scores = []
        for qcol in question_cols:
            max_match = re.search(r"/(\d+\.?\d*)", qcol)
            q_max_scores.append(float(max_match.group(1)) if max_match else 0)

        # Calculate per-question normalized scores (0-100)
        for i, qcol in enumerate(question_cols):
            q_norm_col = f"Q{i+1}_Normalized"
            if q_max_scores[i] > 0:
                df[q_norm_col] = (df[qcol] / q_max_scores[i]) * 100
            else:
                df[q_norm_col] = 0

    # Attach metadata
    df["Class_ID"] = metadata.get("class_id", "Unknown")
    df["Activity_Type"] = metadata.get("activity_type", "Unknown")
    df["Topic"] = metadata.get("topic", "Unknown")
    df["Week"] = metadata.get("week", 0)
    df["Source_File"] = metadata.get("raw_filename", "")

    # Normalize score (already on 100 scale from LMS)
    df["Normalized_Score"] = df.get("Grade", pd.Series(dtype=float))

    # Calculate pace
    if "Duration_sec" in df.columns and "Normalized_Score" in df.columns:
        df["Pace"] = df.apply(
            lambda row: row["Duration_sec"] / max(row["Normalized_Score"], 1)
            if row["Normalized_Score"] > 0
            else 0,
            axis=1,
        )

    # Select and return relevant columns
    keep_cols = [
        "Student_ID", "Student_Name", "First_Name", "Last_Name", "Email",
        "Class_ID", "Activity_Type", "Topic", "Week",
        "Grade", "Normalized_Score", "Time_Taken", "Duration_sec", "Pace",
        "Started_On", "Completed", "Num_Questions", "Source_File",
    ]
    # Add normalized question columns
    q_norm_cols = [c for c in df.columns if c.startswith("Q") and c.endswith("_Normalized")]
    keep_cols.extend(q_norm_cols)
    # Also keep raw question columns
    keep_cols.extend(question_cols)

    existing_cols = [c for c in keep_cols if c in df.columns]
    return df[existing_cols]


def load_data_from_folder(data_path: str) -> pd.DataFrame:
    """Load all CSV files from the data folder structure."""
    all_dfs = []
    data_path = Path(data_path)

    if not data_path.exists():
        return pd.DataFrame()

    for class_dir in sorted(data_path.iterdir()):
        if not class_dir.is_dir():
            continue

        for csv_file in sorted(class_dir.glob("*.csv")):
            metadata = extract_metadata_from_filename(csv_file.name)
            # Override class_id from folder name if not extracted
            if metadata["class_id"] is None:
                metadata["class_id"] = class_dir.name

            df = read_single_csv(str(csv_file), metadata)
            if not df.empty:
                all_dfs.append(df)

    if all_dfs:
        return pd.concat(all_dfs, ignore_index=True)
    return pd.DataFrame()


def load_uploaded_files(uploaded_files) -> pd.DataFrame:
    """Process manually uploaded CSV files."""
    all_dfs = []

    for uploaded_file in uploaded_files:
        metadata = extract_metadata_from_filename(uploaded_file.name)
        # Save to temp and read
        import tempfile
        with tempfile.NamedTemporaryFile(delete=False, suffix=".csv") as tmp:
            tmp.write(uploaded_file.getvalue())
            tmp_path = tmp.name

        df = read_single_csv(tmp_path, metadata)
        os.unlink(tmp_path)

        if not df.empty:
            all_dfs.append(df)

    if all_dfs:
        return pd.concat(all_dfs, ignore_index=True)
    return pd.DataFrame()

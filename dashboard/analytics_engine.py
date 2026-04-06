"""
Analytics Engine for Recap Intelligence 2.0
Implements: Reliability, Knowledge Gap, Readiness, Dependency, Growth Velocity engines.
"""

import pandas as pd
import numpy as np
from scipy import stats


# =============================================================================
# 1. RELIABILITY ENGINE - AI/Anomaly Detection
# =============================================================================

def detect_reliability_flags(df: pd.DataFrame, score_threshold: float = 85, percentile: float = 15) -> pd.DataFrame:
    """
    Flag students who score >= score_threshold but complete in <= P-percentile duration.
    These are potential AI/cheating red flags.

    Quadrants:
    - Red Flag/AI: High Score + Low Duration
    - High Performer: High Score + Normal/High Duration
    - Struggler: Low Score + High Duration
    - Low Engagement: Low Score + Low Duration
    """
    if df.empty:
        return df

    result = df.copy()

    # Calculate P15 threshold per activity group
    group_cols = ["Activity_Type", "Topic", "Class_ID"]
    existing = [c for c in group_cols if c in result.columns]

    if existing and "Duration_sec" in result.columns:
        p15 = result.groupby(existing)["Duration_sec"].transform(
            lambda x: np.percentile(x.dropna(), percentile) if len(x.dropna()) > 0 else 0
        )
        median_duration = result.groupby(existing)["Duration_sec"].transform("median")
    else:
        p15 = result["Duration_sec"].quantile(percentile / 100) if "Duration_sec" in result.columns else 0
        median_duration = result["Duration_sec"].median() if "Duration_sec" in result.columns else 0

    # Flag red flags
    result["Duration_P15"] = p15
    result["Duration_Median"] = median_duration
    result["Is_Red_Flag"] = (
        (result["Normalized_Score"] >= score_threshold) &
        (result["Duration_sec"] <= p15) &
        (result["Duration_sec"] > 0)
    )

    # Assign quadrants
    def assign_quadrant(row):
        high_score = row.get("Normalized_Score", 0) >= score_threshold
        low_duration = row.get("Duration_sec", 0) <= row.get("Duration_P15", 0)

        if high_score and low_duration and row.get("Duration_sec", 0) > 0:
            return "Red Flag / AI Suspect"
        elif high_score and not low_duration:
            return "High Performer"
        elif not high_score and not low_duration:
            return "Struggler"
        else:
            return "Low Engagement"

    result["Quadrant"] = result.apply(assign_quadrant, axis=1)

    return result


# =============================================================================
# 2. KNOWLEDGE GAP ENGINE
# =============================================================================

def analyze_knowledge_gaps(df: pd.DataFrame, gap_threshold: float = 30) -> pd.DataFrame:
    """
    Compare Worksheet vs Quiz scores per student per topic/week.
    Flag when gap > threshold.
    """
    if df.empty:
        return pd.DataFrame()

    # Get worksheet averages
    worksheet = df[df["Activity_Type"] == "Worksheet"].groupby(
        ["Student_ID", "Student_Name", "Class_ID", "Week", "Topic"]
    )["Normalized_Score"].mean().reset_index()
    worksheet.columns = ["Student_ID", "Student_Name", "Class_ID", "Week", "Topic", "Worksheet_Score"]

    # Get quiz averages
    quiz = df[df["Activity_Type"] == "Quiz"].groupby(
        ["Student_ID", "Student_Name", "Class_ID", "Week", "Topic"]
    )["Normalized_Score"].mean().reset_index()
    quiz.columns = ["Student_ID", "Student_Name", "Class_ID", "Week", "Topic", "Quiz_Score"]

    # Merge
    gaps = pd.merge(
        worksheet, quiz,
        on=["Student_ID", "Student_Name", "Class_ID"],
        how="outer",
        suffixes=("_ws", "_qz"),
    )

    if gaps.empty:
        # Fall back: compare at student-class level
        ws_avg = df[df["Activity_Type"] == "Worksheet"].groupby(
            ["Student_ID", "Student_Name", "Class_ID"]
        )["Normalized_Score"].mean().reset_index()
        ws_avg.columns = ["Student_ID", "Student_Name", "Class_ID", "Worksheet_Score"]

        qz_avg = df[df["Activity_Type"] == "Quiz"].groupby(
            ["Student_ID", "Student_Name", "Class_ID"]
        )["Normalized_Score"].mean().reset_index()
        qz_avg.columns = ["Student_ID", "Student_Name", "Class_ID", "Quiz_Score"]

        gaps = pd.merge(ws_avg, qz_avg, on=["Student_ID", "Student_Name", "Class_ID"], how="outer")

    if "Worksheet_Score" in gaps.columns and "Quiz_Score" in gaps.columns:
        gaps["Gap"] = gaps["Worksheet_Score"] - gaps["Quiz_Score"]
        gaps["Abs_Gap"] = gaps["Gap"].abs()
        gaps["Gap_Flagged"] = gaps["Abs_Gap"] > gap_threshold
    else:
        gaps["Gap"] = 0
        gaps["Abs_Gap"] = 0
        gaps["Gap_Flagged"] = False

    return gaps


def get_topic_gap_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Get average Worksheet vs Quiz scores per topic for gap analysis."""
    if df.empty:
        return pd.DataFrame()

    activity_types = ["Worksheet", "Quiz", "Self-check", "Self-review", "Finger Exercise"]
    result = []

    for topic in df["Topic"].unique():
        topic_data = df[df["Topic"] == topic]
        week = topic_data["Week"].mode().iloc[0] if not topic_data["Week"].mode().empty else 0

        row = {"Topic": topic, "Week": week}
        for act in activity_types:
            act_data = topic_data[topic_data["Activity_Type"] == act]
            row[f"{act}_Avg"] = act_data["Normalized_Score"].mean() if not act_data.empty else None
            row[f"{act}_Count"] = len(act_data)

        if row.get("Worksheet_Avg") is not None and row.get("Quiz_Avg") is not None:
            row["WS_Quiz_Gap"] = row["Worksheet_Avg"] - row["Quiz_Avg"]
        else:
            row["WS_Quiz_Gap"] = None

        result.append(row)

    return pd.DataFrame(result).sort_values("Week")


# =============================================================================
# 3. READINESS PREDICTOR (UTS/UAS)
# =============================================================================

def predict_readiness(df: pd.DataFrame) -> pd.DataFrame:
    """
    Weighted readiness score per student:
    40% Worksheet + 30% Quiz + 20% Finger Exercise + 10% Self-check

    Categories: High Risk (<50), Medium (50-70), Safe (>=70)
    """
    if df.empty:
        return pd.DataFrame()

    weights = {
        "Worksheet": 0.40,
        "Quiz": 0.30,
        "Finger Exercise": 0.20,
        "Self-check": 0.10,
    }

    students = df.groupby(["Student_ID", "Student_Name", "Class_ID"])

    results = []
    for (sid, sname, cid), group in students:
        row = {"Student_ID": sid, "Student_Name": sname, "Class_ID": cid}

        weighted_sum = 0
        total_weight = 0

        for act_type, weight in weights.items():
            act_data = group[group["Activity_Type"] == act_type]
            if not act_data.empty:
                avg_score = act_data["Normalized_Score"].mean()
                row[f"{act_type}_Avg"] = round(avg_score, 2)
                weighted_sum += avg_score * weight
                total_weight += weight
            else:
                row[f"{act_type}_Avg"] = None

        # Normalize weighted score by actual weight (in case some activities missing)
        if total_weight > 0:
            row["Readiness_Score"] = round(weighted_sum / total_weight, 2)
        else:
            row["Readiness_Score"] = 0

        # Calculate trend (growth velocity)
        week_scores = group.groupby("Week")["Normalized_Score"].mean().sort_index()
        if len(week_scores) >= 2:
            slope, _, _, _, _ = stats.linregress(range(len(week_scores)), week_scores.values)
            row["Trend_Slope"] = round(slope, 4)
        else:
            row["Trend_Slope"] = 0

        # Knowledge gap score
        ws_avg = group[group["Activity_Type"] == "Worksheet"]["Normalized_Score"].mean()
        qz_avg = group[group["Activity_Type"] == "Quiz"]["Normalized_Score"].mean()
        if not np.isnan(ws_avg) and not np.isnan(qz_avg):
            row["Gap_Score"] = round(abs(ws_avg - qz_avg), 2)
        else:
            row["Gap_Score"] = 0

        # Risk category
        rs = row["Readiness_Score"]
        if rs < 50:
            row["Risk_Category"] = "High Risk"
        elif rs < 70:
            row["Risk_Category"] = "Medium Risk"
        else:
            row["Risk_Category"] = "Safe"

        # At-risk triggers
        triggers = []
        if row.get("Quiz_Avg") is not None and row["Quiz_Avg"] < 60:
            triggers.append("Quiz avg < 60")
        if row["Gap_Score"] > 30:
            triggers.append("Knowledge gap > 30")
        if row["Trend_Slope"] < -2:
            triggers.append("Declining trend")
        row["Risk_Triggers"] = "; ".join(triggers) if triggers else "None"

        results.append(row)

    return pd.DataFrame(results)


# =============================================================================
# 4. DEPENDENCY CORRELATION ENGINE
# =============================================================================

def compute_topic_dependencies(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute Pearson correlation between topics/weeks
    to show knowledge dependency chains.
    """
    if df.empty:
        return pd.DataFrame()

    # Pivot: rows = students, columns = topics, values = avg score
    pivot = df.pivot_table(
        index="Student_ID",
        columns="Topic",
        values="Normalized_Score",
        aggfunc="mean",
    )

    if pivot.shape[1] < 2:
        return pd.DataFrame()

    # Compute correlation matrix
    corr_matrix = pivot.corr(method="pearson")

    return corr_matrix


# =============================================================================
# 5. GROWTH VELOCITY ENGINE
# =============================================================================

def compute_growth_velocity(df: pd.DataFrame) -> pd.DataFrame:
    """
    For each student, compute the slope of their score trend across weeks.
    Classify as: Improving (slope > 2), Stable (-2 to 2), Declining (< -2).
    """
    if df.empty:
        return pd.DataFrame()

    results = []
    students = df.groupby(["Student_ID", "Student_Name", "Class_ID"])

    for (sid, sname, cid), group in students:
        week_scores = group.groupby("Week")["Normalized_Score"].mean().sort_index()

        row = {
            "Student_ID": sid,
            "Student_Name": sname,
            "Class_ID": cid,
            "Weeks_Data": len(week_scores),
            "First_Week_Avg": round(week_scores.iloc[0], 2) if len(week_scores) > 0 else 0,
            "Last_Week_Avg": round(week_scores.iloc[-1], 2) if len(week_scores) > 0 else 0,
            "Overall_Avg": round(week_scores.mean(), 2) if len(week_scores) > 0 else 0,
        }

        if len(week_scores) >= 2:
            slope, intercept, r_value, p_value, std_err = stats.linregress(
                range(len(week_scores)), week_scores.values
            )
            row["Slope"] = round(slope, 4)
            row["R_Squared"] = round(r_value ** 2, 4)

            if slope > 2:
                row["Trend"] = "Improving"
            elif slope < -2:
                row["Trend"] = "Declining"
            else:
                row["Trend"] = "Stable"
        else:
            row["Slope"] = 0
            row["R_Squared"] = 0
            row["Trend"] = "Insufficient Data"

        # Per-week scores for chart
        for week, score in week_scores.items():
            row[f"Week_{week}"] = round(score, 2)

        results.append(row)

    return pd.DataFrame(results)


# =============================================================================
# 6. PARTICIPATION ANALYSIS
# =============================================================================

def analyze_participation(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute participation rates per activity type per class.
    For funnel analysis: Self-check → Self-review → Finger Exercise → Worksheet
    """
    if df.empty:
        return pd.DataFrame()

    funnel_order = ["Self-check", "Self-review", "Finger Exercise", "Worksheet"]

    results = []
    for class_id in df["Class_ID"].unique():
        class_data = df[df["Class_ID"] == class_id]
        total_students = class_data["Student_ID"].nunique()

        row = {"Class_ID": class_id, "Total_Students": total_students}

        for act_type in funnel_order:
            act_data = class_data[class_data["Activity_Type"] == act_type]
            participants = act_data["Student_ID"].nunique()
            row[f"{act_type}_Participants"] = participants
            row[f"{act_type}_Rate"] = round(participants / max(total_students, 1) * 100, 1)

        # Also add Quiz
        quiz_data = class_data[class_data["Activity_Type"] == "Quiz"]
        row["Quiz_Participants"] = quiz_data["Student_ID"].nunique()
        row["Quiz_Rate"] = round(quiz_data["Student_ID"].nunique() / max(total_students, 1) * 100, 1)

        results.append(row)

    return pd.DataFrame(results)


# =============================================================================
# 7. CROSS-CLASS BENCHMARK
# =============================================================================

def compute_class_benchmarks(df: pd.DataFrame) -> pd.DataFrame:
    """Compare average performance across classes for each activity type."""
    if df.empty:
        return pd.DataFrame()

    benchmarks = df.groupby(["Class_ID", "Activity_Type"]).agg(
        Avg_Score=("Normalized_Score", "mean"),
        Median_Score=("Normalized_Score", "median"),
        Std_Score=("Normalized_Score", "std"),
        Student_Count=("Student_ID", "nunique"),
        Avg_Duration=("Duration_sec", "mean"),
    ).reset_index()

    benchmarks = benchmarks.round(2)
    return benchmarks


# =============================================================================
# 8. AUTOMATED FEEDBACK GENERATOR
# =============================================================================

def generate_feedback(readiness_df: pd.DataFrame) -> pd.DataFrame:
    """Generate automated feedback messages for at-risk students."""
    if readiness_df.empty:
        return pd.DataFrame()

    feedbacks = []
    for _, row in readiness_df.iterrows():
        if row["Risk_Category"] == "High Risk":
            msg = (
                f"⚠️ {row['Student_Name']} membutuhkan perhatian segera. "
                f"Skor kesiapan: {row['Readiness_Score']:.1f}/100. "
            )
            if row.get("Risk_Triggers", "None") != "None":
                msg += f"Trigger: {row['Risk_Triggers']}. "
            msg += "Disarankan untuk konsultasi dengan dosen pengampu."
            feedbacks.append({"Student_ID": row["Student_ID"], "Student_Name": row["Student_Name"],
                            "Class_ID": row["Class_ID"], "Risk": row["Risk_Category"],
                            "Feedback": msg})

        elif row["Risk_Category"] == "Medium Risk":
            msg = (
                f"📊 {row['Student_Name']} perlu peningkatan. "
                f"Skor kesiapan: {row['Readiness_Score']:.1f}/100. "
                f"Fokus pada area dengan skor terendah."
            )
            feedbacks.append({"Student_ID": row["Student_ID"], "Student_Name": row["Student_Name"],
                            "Class_ID": row["Class_ID"], "Risk": row["Risk_Category"],
                            "Feedback": msg})

    return pd.DataFrame(feedbacks)

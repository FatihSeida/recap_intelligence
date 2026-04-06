"""
Recap Intelligence 2.0 - OOP Grade Intelligence Dashboard
Main Streamlit Application

Tabs:
1. Overview - KPI metrics + C1 Mastery Heatmap
2. Behavior & Integrity - C2 Scatter + C5 Funnel
3. Curriculum Insight - C3 Trend + C4 Gap + C7 Benchmark + C8 Correlation
4. Predictive & Student Detail - C6 Risk + C9 Growth + Readiness
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import os
import sys

# Add current directory to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from data_ingestion import load_data_from_folder, load_uploaded_files
from data_processing import process_pipeline, get_student_summary
from analytics_engine import (
    detect_reliability_flags,
    analyze_knowledge_gaps,
    get_topic_gap_summary,
    predict_readiness,
    compute_topic_dependencies,
    compute_growth_velocity,
    analyze_participation,
    compute_class_benchmarks,
    generate_feedback,
)

# =============================================================================
# PAGE CONFIG
# =============================================================================
st.set_page_config(
    page_title="Recap Intelligence 2.0",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)

# =============================================================================
# CUSTOM CSS
# =============================================================================
st.markdown("""
<style>
    /* Main theme */
    .main .block-container { padding-top: 1rem; max-width: 1400px; }

    /* Metric cards */
    .metric-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 1.2rem;
        border-radius: 12px;
        color: white;
        text-align: center;
        box-shadow: 0 4px 15px rgba(0,0,0,0.1);
    }
    .metric-card h3 { margin: 0; font-size: 0.85rem; opacity: 0.9; font-weight: 400; }
    .metric-card h1 { margin: 0.3rem 0 0 0; font-size: 2rem; font-weight: 700; }
    .metric-card-green { background: linear-gradient(135deg, #11998e 0%, #38ef7d 100%); }
    .metric-card-orange { background: linear-gradient(135deg, #f093fb 0%, #f5576c 100%); }
    .metric-card-blue { background: linear-gradient(135deg, #4facfe 0%, #00f2fe 100%); }
    .metric-card-red { background: linear-gradient(135deg, #eb3349 0%, #f45c43 100%); }
    .metric-card-purple { background: linear-gradient(135deg, #a18cd1 0%, #fbc2eb 100%); }

    /* Risk badges */
    .risk-high { color: #ff4444; font-weight: bold; }
    .risk-medium { color: #ffbb33; font-weight: bold; }
    .risk-safe { color: #00C851; font-weight: bold; }

    /* Tab styling */
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
    }
    .stTabs [data-baseweb="tab"] {
        padding: 10px 20px;
        border-radius: 8px 8px 0 0;
    }

    /* Header */
    .dashboard-header {
        text-align: center;
        padding: 1rem 0;
        background: linear-gradient(135deg, #0c0c1d 0%, #1a1a3e 100%);
        border-radius: 12px;
        margin-bottom: 1rem;
        color: white;
    }
    .dashboard-header h1 { margin: 0; font-size: 1.8rem; }
    .dashboard-header p { margin: 0.3rem 0 0 0; opacity: 0.7; font-size: 0.9rem; }
</style>
""", unsafe_allow_html=True)

# =============================================================================
# SIDEBAR & DATA LOADING
# =============================================================================

def render_sidebar():
    """Render sidebar with data source and filter controls."""
    with st.sidebar:
        st.markdown("## 🎓 Recap Intelligence 2.0")
        st.markdown("---")

        # Data source selection
        st.markdown("### 📁 Data Source")
        data_mode = st.radio(
            "Pilih sumber data:",
            ["Auto-read dari folder", "Upload manual", "Keduanya"],
            index=0,
        )

        master_df = pd.DataFrame()

        # Auto-read
        if data_mode in ["Auto-read dari folder", "Keduanya"]:
            data_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data")
            if os.path.exists(data_path):
                with st.spinner("Loading data dari folder..."):
                    raw_df = load_data_from_folder(data_path)
                    if not raw_df.empty:
                        master_df = process_pipeline(raw_df)
                        st.success(f"✅ {len(raw_df)} records loaded dari folder")
                    else:
                        st.warning("⚠️ Tidak ada data ditemukan di folder")
            else:
                st.error(f"❌ Folder data tidak ditemukan")

        # Manual upload
        if data_mode in ["Upload manual", "Keduanya"]:
            uploaded_files = st.file_uploader(
                "Upload file CSV",
                type=["csv"],
                accept_multiple_files=True,
                key="csv_uploader",
            )
            if uploaded_files:
                with st.spinner("Processing uploaded files..."):
                    uploaded_df = load_uploaded_files(uploaded_files)
                    if not uploaded_df.empty:
                        uploaded_processed = process_pipeline(uploaded_df)
                        if not master_df.empty:
                            master_df = pd.concat([master_df, uploaded_processed], ignore_index=True)
                        else:
                            master_df = uploaded_processed
                        st.success(f"✅ {len(uploaded_df)} records dari upload")

        st.markdown("---")

        # Filters
        if not master_df.empty:
            st.markdown("### 🔍 Filters")

            # Class filter
            classes = sorted(master_df["Class_ID"].unique())
            selected_classes = st.multiselect(
                "Kelas:",
                options=classes,
                default=classes,
                key="class_filter",
            )

            # Week filter
            weeks = sorted(master_df["Week"].unique())
            selected_weeks = st.multiselect(
                "Week:",
                options=weeks,
                default=weeks,
                key="week_filter",
            )

            # Activity filter
            activities = sorted(master_df["Activity_Type"].unique())
            selected_activities = st.multiselect(
                "Activity Type:",
                options=activities,
                default=activities,
                key="activity_filter",
            )

            # Apply filters
            mask = (
                master_df["Class_ID"].isin(selected_classes) &
                master_df["Week"].isin(selected_weeks) &
                master_df["Activity_Type"].isin(selected_activities)
            )
            filtered_df = master_df[mask]

            st.markdown("---")

            # Anonymization toggle
            st.markdown("### 🔒 Privacy")
            anonymize = st.toggle("Mode Anonim", value=False, key="anonymize")

            if anonymize and not filtered_df.empty:
                filtered_df = filtered_df.copy()
                # Map names to anonymous IDs
                unique_names = filtered_df["Student_Name"].unique()
                anon_map = {name: f"Student_{i+1:03d}" for i, name in enumerate(unique_names)}
                filtered_df["Student_Name"] = filtered_df["Student_Name"].map(anon_map)

            # Data info
            st.markdown("---")
            st.markdown("### 📊 Data Info")
            st.markdown(f"- **Records:** {len(filtered_df):,}")
            st.markdown(f"- **Students:** {filtered_df['Student_ID'].nunique()}")
            st.markdown(f"- **Classes:** {filtered_df['Class_ID'].nunique()}")
            st.markdown(f"- **Weeks:** {filtered_df['Week'].nunique()}")

            # Export
            st.markdown("---")
            if st.button("📥 Export Data (CSV)", key="export_btn"):
                csv = filtered_df.to_csv(index=False)
                st.download_button(
                    "Download CSV",
                    data=csv,
                    file_name="recap_intelligence_export.csv",
                    mime="text/csv",
                )

            return filtered_df, anonymize
        else:
            return pd.DataFrame(), False


# =============================================================================
# TAB 1: OVERVIEW
# =============================================================================

def render_overview(df: pd.DataFrame):
    """Render Overview tab with KPIs and C1 Mastery Heatmap."""

    if df.empty:
        st.warning("Tidak ada data untuk ditampilkan.")
        return

    # KPI METRICS
    st.markdown("### 📈 Key Performance Indicators")

    total_students = df["Student_ID"].nunique()
    total_classes = df["Class_ID"].nunique()
    avg_score = df["Normalized_Score"].mean()
    total_activities = len(df)
    weeks_covered = df["Week"].nunique()

    # At-risk count
    readiness = predict_readiness(df)
    high_risk_count = len(readiness[readiness["Risk_Category"] == "High Risk"]) if not readiness.empty else 0
    safe_count = len(readiness[readiness["Risk_Category"] == "Safe"]) if not readiness.empty else 0

    col1, col2, col3, col4, col5, col6 = st.columns(6)

    with col1:
        st.markdown(f"""
        <div class="metric-card">
            <h3>Total Mahasiswa</h3>
            <h1>{total_students}</h1>
        </div>""", unsafe_allow_html=True)
    with col2:
        st.markdown(f"""
        <div class="metric-card metric-card-green">
            <h3>Total Kelas</h3>
            <h1>{total_classes}</h1>
        </div>""", unsafe_allow_html=True)
    with col3:
        st.markdown(f"""
        <div class="metric-card metric-card-blue">
            <h3>Rata-rata Skor</h3>
            <h1>{avg_score:.1f}</h1>
        </div>""", unsafe_allow_html=True)
    with col4:
        st.markdown(f"""
        <div class="metric-card metric-card-purple">
            <h3>Week Covered</h3>
            <h1>{weeks_covered}</h1>
        </div>""", unsafe_allow_html=True)
    with col5:
        st.markdown(f"""
        <div class="metric-card metric-card-red">
            <h3>High Risk</h3>
            <h1>{high_risk_count}</h1>
        </div>""", unsafe_allow_html=True)
    with col6:
        st.markdown(f"""
        <div class="metric-card metric-card-green">
            <h3>Safe Students</h3>
            <h1>{safe_count}</h1>
        </div>""", unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # C1: CONCEPTUAL MASTERY HEATMAP
    st.markdown("### 🔥 C1 - Conceptual Mastery Heatmap")
    st.caption("Rata-rata skor per topik dan activity type. Warna lebih gelap = skor lebih tinggi.")

    heatmap_data = df.pivot_table(
        index="Topic",
        columns="Activity_Type",
        values="Normalized_Score",
        aggfunc="mean",
    ).round(1)

    if not heatmap_data.empty:
        # Sort by week order
        topic_week = df.groupby("Topic")["Week"].first().to_dict()
        heatmap_data["_week"] = heatmap_data.index.map(topic_week)
        heatmap_data = heatmap_data.sort_values("_week")
        heatmap_data = heatmap_data.drop("_week", axis=1)

        fig_heatmap = go.Figure(data=go.Heatmap(
            z=heatmap_data.values,
            x=heatmap_data.columns.tolist(),
            y=heatmap_data.index.tolist(),
            colorscale="RdYlGn",
            zmin=0,
            zmax=100,
            text=heatmap_data.values.round(1),
            texttemplate="%{text}",
            textfont={"size": 12},
            hovertemplate="Topic: %{y}<br>Activity: %{x}<br>Avg Score: %{z:.1f}<extra></extra>",
        ))
        fig_heatmap.update_layout(
            height=400,
            margin=dict(l=10, r=10, t=30, b=10),
            xaxis_title="Activity Type",
            yaxis_title="Topic",
            yaxis=dict(autorange="reversed"),
        )
        st.plotly_chart(fig_heatmap, use_container_width=True)
    else:
        st.info("Data tidak cukup untuk heatmap.")

    # Score Distribution
    st.markdown("### 📊 Score Distribution per Activity Type")
    col_left, col_right = st.columns(2)

    with col_left:
        fig_box = px.box(
            df,
            x="Activity_Type",
            y="Normalized_Score",
            color="Activity_Type",
            title="Score Distribution",
            color_discrete_sequence=px.colors.qualitative.Set2,
        )
        fig_box.update_layout(
            showlegend=False,
            height=350,
            margin=dict(l=10, r=10, t=40, b=10),
        )
        st.plotly_chart(fig_box, use_container_width=True)

    with col_right:
        # Per-class average
        class_avg = df.groupby("Class_ID")["Normalized_Score"].mean().reset_index()
        class_avg.columns = ["Class", "Avg Score"]
        fig_bar = px.bar(
            class_avg,
            x="Class",
            y="Avg Score",
            color="Class",
            title="Average Score per Class",
            color_discrete_sequence=px.colors.qualitative.Pastel,
        )
        fig_bar.update_layout(
            showlegend=False,
            height=350,
            margin=dict(l=10, r=10, t=40, b=10),
        )
        st.plotly_chart(fig_bar, use_container_width=True)


# =============================================================================
# TAB 2: BEHAVIOR & INTEGRITY
# =============================================================================

def render_behavior(df: pd.DataFrame):
    """Render Behavior & Integrity tab with C2 Scatter and C5 Funnel."""

    if df.empty:
        st.warning("Tidak ada data untuk ditampilkan.")
        return

    # C2: BEHAVIOR SCATTER PLOT
    st.markdown("### 🔍 C2 - Behavior Analysis: Duration vs Score")
    st.caption("Scatter plot durasi vs skor. Kuadran merah menunjukkan potensi penggunaan AI (skor tinggi, waktu sangat singkat).")

    flagged_df = detect_reliability_flags(df)

    # Filter controls for scatter
    col_f1, col_f2 = st.columns(2)
    with col_f1:
        scatter_activity = st.selectbox(
            "Activity Type:",
            options=["Semua"] + sorted(df["Activity_Type"].unique().tolist()),
            key="scatter_activity",
        )
    with col_f2:
        scatter_class = st.selectbox(
            "Class:",
            options=["Semua"] + sorted(df["Class_ID"].unique().tolist()),
            key="scatter_class",
        )

    plot_df = flagged_df.copy()
    if scatter_activity != "Semua":
        plot_df = plot_df[plot_df["Activity_Type"] == scatter_activity]
    if scatter_class != "Semua":
        plot_df = plot_df[plot_df["Class_ID"] == scatter_class]

    if not plot_df.empty and "Duration_sec" in plot_df.columns:
        plot_df = plot_df[plot_df["Duration_sec"] > 0]
        plot_df["Duration_min"] = plot_df["Duration_sec"] / 60

        # Color by quadrant
        color_map = {
            "Red Flag / AI Suspect": "#ff4444",
            "High Performer": "#00C851",
            "Struggler": "#ffbb33",
            "Low Engagement": "#999999",
        }

        fig_scatter = px.scatter(
            plot_df,
            x="Duration_min",
            y="Normalized_Score",
            color="Quadrant",
            color_discrete_map=color_map,
            hover_data=["Student_Name", "Activity_Type", "Topic", "Class_ID"],
            title="Duration (minutes) vs Score",
            opacity=0.7,
            size_max=10,
        )

        # Add P15 threshold line
        if "Duration_P15" in plot_df.columns:
            p15_min = plot_df["Duration_P15"].median() / 60
            fig_scatter.add_vline(
                x=p15_min,
                line_dash="dash",
                line_color="red",
                annotation_text=f"P15: {p15_min:.1f} min",
            )

        # Add score threshold line
        fig_scatter.add_hline(
            y=85,
            line_dash="dash",
            line_color="blue",
            annotation_text="Score: 85",
        )

        fig_scatter.update_layout(
            height=500,
            margin=dict(l=10, r=10, t=40, b=10),
            xaxis_title="Duration (minutes)",
            yaxis_title="Score",
        )
        st.plotly_chart(fig_scatter, use_container_width=True)

        # Red flag summary
        red_flags = plot_df[plot_df["Quadrant"] == "Red Flag / AI Suspect"]
        if not red_flags.empty:
            st.markdown(f"#### ⚠️ Red Flags Detected: {len(red_flags)}")
            red_summary = red_flags.groupby(["Student_Name", "Class_ID"]).agg(
                Count=("Normalized_Score", "count"),
                Avg_Score=("Normalized_Score", "mean"),
                Avg_Duration_min=("Duration_min", "mean"),
            ).reset_index().round(2)
            red_summary = red_summary.sort_values("Count", ascending=False)
            st.dataframe(red_summary, use_container_width=True, hide_index=True)
        else:
            st.success("✅ Tidak ada red flag terdeteksi.")

        # Quadrant distribution
        st.markdown("#### 📊 Quadrant Distribution")
        quad_counts = plot_df["Quadrant"].value_counts().reset_index()
        quad_counts.columns = ["Quadrant", "Count"]
        fig_pie = px.pie(
            quad_counts,
            values="Count",
            names="Quadrant",
            color="Quadrant",
            color_discrete_map=color_map,
            hole=0.4,
        )
        fig_pie.update_layout(height=300, margin=dict(l=10, r=10, t=10, b=10))
        st.plotly_chart(fig_pie, use_container_width=True)

    else:
        st.info("Data durasi tidak tersedia untuk analisis.")

    st.markdown("---")

    # C5: PARTICIPATION FUNNEL
    st.markdown("### 📊 C5 - Participation Funnel")
    st.caption("Drop-off analysis: berapa banyak mahasiswa yang menyelesaikan setiap tahap aktivitas.")

    participation = analyze_participation(df)

    if not participation.empty:
        funnel_stages = ["Self-check", "Self-review", "Finger Exercise", "Worksheet"]

        for _, row in participation.iterrows():
            st.markdown(f"**Class {row['Class_ID']}** (Total: {row['Total_Students']} students)")

            funnel_values = []
            funnel_labels = []
            for stage in funnel_stages:
                key = f"{stage}_Participants"
                if key in row:
                    funnel_values.append(row[key])
                    funnel_labels.append(f"{stage} ({row[key]})")

            if funnel_values:
                fig_funnel = go.Figure(go.Funnel(
                    y=funnel_labels,
                    x=funnel_values,
                    textinfo="value+percent initial",
                    marker=dict(color=["#667eea", "#764ba2", "#f093fb", "#11998e"]),
                ))
                fig_funnel.update_layout(
                    height=250,
                    margin=dict(l=10, r=10, t=10, b=10),
                )
                st.plotly_chart(fig_funnel, use_container_width=True)
    else:
        st.info("Data partisipasi tidak tersedia.")


# =============================================================================
# TAB 3: CURRICULUM INSIGHT
# =============================================================================

def render_curriculum(df: pd.DataFrame):
    """Render Curriculum Insight with C3, C4, C7, C8."""

    if df.empty:
        st.warning("Tidak ada data untuk ditampilkan.")
        return

    # C3: HISTORICAL TREND LINE
    st.markdown("### 📈 C3 - Historical Score Trend (Week-by-Week)")
    st.caption("Trend skor rata-rata per minggu, dipisah berdasarkan activity type.")

    trend_data = df.groupby(["Week", "Activity_Type"])["Normalized_Score"].mean().reset_index()
    trend_data = trend_data.sort_values("Week")

    if not trend_data.empty:
        fig_trend = px.line(
            trend_data,
            x="Week",
            y="Normalized_Score",
            color="Activity_Type",
            markers=True,
            title="Average Score Trend per Week",
            color_discrete_sequence=px.colors.qualitative.Set2,
        )
        fig_trend.update_layout(
            height=400,
            margin=dict(l=10, r=10, t=40, b=10),
            xaxis_title="Week",
            yaxis_title="Average Score",
            yaxis=dict(range=[0, 105]),
            xaxis=dict(dtick=1),
        )
        st.plotly_chart(fig_trend, use_container_width=True)

    st.markdown("---")

    # C4: KNOWLEDGE GAP ANALYSIS
    st.markdown("### 📊 C4 - Knowledge Gap Analysis (Worksheet vs Quiz)")
    st.caption("Perbandingan skor Worksheet vs Quiz per topik. Gap > 30 di-flag.")

    gap_summary = get_topic_gap_summary(df)

    if not gap_summary.empty:
        col1, col2 = st.columns([2, 1])

        with col1:
            # Side-by-side bar chart
            gap_melted = gap_summary.melt(
                id_vars=["Topic", "Week"],
                value_vars=[c for c in gap_summary.columns if c.endswith("_Avg") and gap_summary[c].notna().any()],
                var_name="Activity",
                value_name="Avg_Score",
            )
            gap_melted["Activity"] = gap_melted["Activity"].str.replace("_Avg", "")
            gap_melted = gap_melted.dropna(subset=["Avg_Score"])

            if not gap_melted.empty:
                fig_gap = px.bar(
                    gap_melted,
                    x="Topic",
                    y="Avg_Score",
                    color="Activity",
                    barmode="group",
                    title="Average Score per Topic & Activity Type",
                    color_discrete_sequence=px.colors.qualitative.Set2,
                )
                fig_gap.update_layout(
                    height=400,
                    margin=dict(l=10, r=10, t=40, b=10),
                    xaxis_tickangle=-30,
                )
                st.plotly_chart(fig_gap, use_container_width=True)

        with col2:
            # Gap table
            gap_display = gap_summary[["Topic", "Worksheet_Avg", "Quiz_Avg", "WS_Quiz_Gap"]].dropna()
            gap_display = gap_display.round(1)
            if not gap_display.empty:
                st.markdown("**Gap Summary:**")
                st.dataframe(gap_display, use_container_width=True, hide_index=True)

    st.markdown("---")

    # C7: CROSS-CLASS BENCHMARK
    st.markdown("### 🏆 C7 - Cross-Class Benchmark")
    st.caption("Perbandingan performa antar kelas per activity type.")

    benchmarks = compute_class_benchmarks(df)

    if not benchmarks.empty:
        # Radar chart per class
        classes = benchmarks["Class_ID"].unique()
        activities = benchmarks["Activity_Type"].unique()

        fig_radar = go.Figure()
        colors = px.colors.qualitative.Set2

        for i, cls in enumerate(classes):
            cls_data = benchmarks[benchmarks["Class_ID"] == cls]
            values = []
            for act in activities:
                act_row = cls_data[cls_data["Activity_Type"] == act]
                values.append(act_row["Avg_Score"].values[0] if not act_row.empty else 0)
            values.append(values[0])  # Close the polygon

            fig_radar.add_trace(go.Scatterpolar(
                r=values,
                theta=list(activities) + [activities[0]],
                name=f"Class {cls}",
                line=dict(color=colors[i % len(colors)]),
            ))

        fig_radar.update_layout(
            polar=dict(radialaxis=dict(visible=True, range=[0, 100])),
            height=450,
            margin=dict(l=60, r=60, t=30, b=30),
        )
        st.plotly_chart(fig_radar, use_container_width=True)

        # Also show as grouped bar
        fig_benchmark_bar = px.bar(
            benchmarks,
            x="Class_ID",
            y="Avg_Score",
            color="Activity_Type",
            barmode="group",
            title="Average Score per Class & Activity",
            color_discrete_sequence=px.colors.qualitative.Set2,
        )
        fig_benchmark_bar.update_layout(
            height=350,
            margin=dict(l=10, r=10, t=40, b=10),
        )
        st.plotly_chart(fig_benchmark_bar, use_container_width=True)

    st.markdown("---")

    # C8: TOPIC DEPENDENCY CORRELATION
    st.markdown("### 🔗 C8 - Topic Dependency Correlation Matrix")
    st.caption("Pearson correlation antar topik. Korelasi tinggi menunjukkan dependency antar materi.")

    corr_matrix = compute_topic_dependencies(df)

    if not corr_matrix.empty:
        fig_corr = go.Figure(data=go.Heatmap(
            z=corr_matrix.values,
            x=corr_matrix.columns.tolist(),
            y=corr_matrix.index.tolist(),
            colorscale="RdBu",
            zmin=-1,
            zmax=1,
            text=corr_matrix.values.round(2),
            texttemplate="%{text}",
            textfont={"size": 11},
            hovertemplate="Topic 1: %{y}<br>Topic 2: %{x}<br>Correlation: %{z:.2f}<extra></extra>",
        ))
        fig_corr.update_layout(
            height=400,
            margin=dict(l=10, r=10, t=30, b=10),
            xaxis_tickangle=-30,
        )
        st.plotly_chart(fig_corr, use_container_width=True)
    else:
        st.info("Data tidak cukup untuk analisis korelasi.")


# =============================================================================
# TAB 4: PREDICTIVE & STUDENT DETAIL
# =============================================================================

def render_predictive(df: pd.DataFrame, anonymize: bool):
    """Render Predictive & Student Detail with C6, C9, Readiness."""

    if df.empty:
        st.warning("Tidak ada data untuk ditampilkan.")
        return

    # READINESS PREDICTOR
    st.markdown("### 🎯 UTS/UAS Readiness Predictor")
    st.caption("Skor kesiapan berdasarkan weighted average: 40% Worksheet + 30% Quiz + 20% Finger Exercise + 10% Self-check")

    readiness = predict_readiness(df)

    if not readiness.empty:
        if anonymize:
            unique_names = readiness["Student_Name"].unique()
            anon_map = {name: f"Student_{i+1:03d}" for i, name in enumerate(unique_names)}
            readiness["Student_Name"] = readiness["Student_Name"].map(anon_map)

        # Risk distribution
        col1, col2, col3 = st.columns(3)
        risk_counts = readiness["Risk_Category"].value_counts()

        with col1:
            hr = risk_counts.get("High Risk", 0)
            st.markdown(f"""
            <div class="metric-card metric-card-red">
                <h3>🔴 High Risk</h3>
                <h1>{hr}</h1>
            </div>""", unsafe_allow_html=True)
        with col2:
            mr = risk_counts.get("Medium Risk", 0)
            st.markdown(f"""
            <div class="metric-card metric-card-orange">
                <h3>🟡 Medium Risk</h3>
                <h1>{mr}</h1>
            </div>""", unsafe_allow_html=True)
        with col3:
            sr = risk_counts.get("Safe", 0)
            st.markdown(f"""
            <div class="metric-card metric-card-green">
                <h3>🟢 Safe</h3>
                <h1>{sr}</h1>
            </div>""", unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)

        # C6: PREDICTIVE RISK MATRIX
        st.markdown("### 🎯 C6 - Predictive Risk Matrix")
        st.caption("Worksheet Avg (X) vs Quiz Avg (Y). Area merah = High Risk.")

        risk_df = readiness.dropna(subset=["Worksheet_Avg", "Quiz_Avg"])
        if not risk_df.empty:
            color_map = {"High Risk": "#ff4444", "Medium Risk": "#ffbb33", "Safe": "#00C851"}

            fig_risk = px.scatter(
                risk_df,
                x="Worksheet_Avg",
                y="Quiz_Avg",
                color="Risk_Category",
                color_discrete_map=color_map,
                hover_data=["Student_Name", "Class_ID", "Readiness_Score"],
                size="Readiness_Score",
                size_max=15,
                title="Worksheet vs Quiz Performance",
            )

            # Add quadrant lines
            fig_risk.add_hline(y=60, line_dash="dash", line_color="gray", opacity=0.5)
            fig_risk.add_vline(x=60, line_dash="dash", line_color="gray", opacity=0.5)

            # Add risk zones
            fig_risk.add_shape(
                type="rect", x0=0, y0=0, x1=60, y1=60,
                fillcolor="rgba(255,68,68,0.08)", line=dict(width=0),
            )
            fig_risk.add_shape(
                type="rect", x0=60, y0=60, x1=100, y1=100,
                fillcolor="rgba(0,200,81,0.08)", line=dict(width=0),
            )

            fig_risk.update_layout(
                height=500,
                margin=dict(l=10, r=10, t=40, b=10),
                xaxis_title="Worksheet Average",
                yaxis_title="Quiz Average",
                xaxis=dict(range=[0, 105]),
                yaxis=dict(range=[0, 105]),
            )
            st.plotly_chart(fig_risk, use_container_width=True)

        st.markdown("---")

        # C9: STUDENT GROWTH VELOCITY
        st.markdown("### 📈 C9 - Student Growth Velocity")
        st.caption("Slope of score trend across weeks. Positive = improving, negative = declining.")

        growth = compute_growth_velocity(df)

        if not growth.empty:
            if anonymize:
                unique_names = growth["Student_Name"].unique()
                anon_map2 = {name: f"Student_{i+1:03d}" for i, name in enumerate(unique_names)}
                growth["Student_Name"] = growth["Student_Name"].map(anon_map2)

            # Growth distribution
            trend_counts = growth["Trend"].value_counts()
            col_g1, col_g2, col_g3, col_g4 = st.columns(4)
            with col_g1:
                st.metric("📈 Improving", trend_counts.get("Improving", 0))
            with col_g2:
                st.metric("➡️ Stable", trend_counts.get("Stable", 0))
            with col_g3:
                st.metric("📉 Declining", trend_counts.get("Declining", 0))
            with col_g4:
                st.metric("❓ Insufficient", trend_counts.get("Insufficient Data", 0))

            # Slope bar chart
            growth_sorted = growth[growth["Trend"] != "Insufficient Data"].sort_values("Slope", ascending=True)
            if not growth_sorted.empty:
                growth_sorted["Color"] = growth_sorted["Trend"].map({
                    "Improving": "#00C851",
                    "Stable": "#ffbb33",
                    "Declining": "#ff4444",
                })

                fig_slope = px.bar(
                    growth_sorted,
                    x="Slope",
                    y="Student_Name",
                    orientation="h",
                    color="Trend",
                    color_discrete_map={"Improving": "#00C851", "Stable": "#ffbb33", "Declining": "#ff4444"},
                    title="Student Growth Slope",
                    hover_data=["Class_ID", "Overall_Avg"],
                )
                fig_slope.update_layout(
                    height=max(400, len(growth_sorted) * 20),
                    margin=dict(l=10, r=10, t=40, b=10),
                    yaxis=dict(categoryorder="total ascending"),
                )
                st.plotly_chart(fig_slope, use_container_width=True)

        st.markdown("---")

        # READINESS TABLE
        st.markdown("### 📋 Student Readiness Detail")

        # Class filter for detail view
        detail_class = st.selectbox(
            "Filter by Class:",
            options=["Semua"] + sorted(readiness["Class_ID"].unique().tolist()),
            key="detail_class",
        )

        display_readiness = readiness.copy()
        if detail_class != "Semua":
            display_readiness = display_readiness[display_readiness["Class_ID"] == detail_class]

        # Sort by risk
        risk_order = {"High Risk": 0, "Medium Risk": 1, "Safe": 2}
        display_readiness["_sort"] = display_readiness["Risk_Category"].map(risk_order)
        display_readiness = display_readiness.sort_values(["_sort", "Readiness_Score"])

        display_cols = [
            "Student_Name", "Class_ID", "Readiness_Score", "Risk_Category",
            "Worksheet_Avg", "Quiz_Avg", "Finger Exercise_Avg", "Self-check_Avg",
            "Trend_Slope", "Gap_Score", "Risk_Triggers",
        ]
        existing_display_cols = [c for c in display_cols if c in display_readiness.columns]

        st.dataframe(
            display_readiness[existing_display_cols],
            use_container_width=True,
            hide_index=True,
            column_config={
                "Readiness_Score": st.column_config.ProgressColumn(
                    "Readiness Score",
                    min_value=0,
                    max_value=100,
                    format="%.1f",
                ),
                "Risk_Category": st.column_config.TextColumn("Risk"),
            },
        )

        st.markdown("---")

        # AUTOMATED FEEDBACK
        st.markdown("### 💬 Automated Feedback for At-Risk Students")
        feedbacks = generate_feedback(readiness)
        if not feedbacks.empty:
            for _, fb in feedbacks.iterrows():
                with st.expander(f"{'🔴' if fb['Risk'] == 'High Risk' else '🟡'} {fb['Student_Name']} ({fb['Class_ID']})"):
                    st.write(fb["Feedback"])
        else:
            st.success("✅ Semua mahasiswa dalam kondisi baik!")

        # INDIVIDUAL STUDENT DETAIL
        st.markdown("---")
        st.markdown("### 👤 Individual Student Detail")

        student_list = sorted(df["Student_Name"].unique())
        selected_student = st.selectbox("Pilih Mahasiswa:", options=student_list, key="student_select")

        if selected_student:
            student_data = df[df["Student_Name"] == selected_student]

            if not student_data.empty:
                col_s1, col_s2, col_s3, col_s4 = st.columns(4)
                with col_s1:
                    st.metric("Class", student_data["Class_ID"].iloc[0])
                with col_s2:
                    st.metric("Overall Avg", f"{student_data['Normalized_Score'].mean():.1f}")
                with col_s3:
                    st.metric("Activities", len(student_data))
                with col_s4:
                    student_readiness = readiness[readiness["Student_Name"] == selected_student]
                    if not student_readiness.empty:
                        st.metric("Readiness", f"{student_readiness['Readiness_Score'].iloc[0]:.1f}")

                # Student score per topic
                student_topic = student_data.groupby(["Topic", "Activity_Type"])["Normalized_Score"].mean().reset_index()
                if not student_topic.empty:
                    fig_student = px.bar(
                        student_topic,
                        x="Topic",
                        y="Normalized_Score",
                        color="Activity_Type",
                        barmode="group",
                        title=f"Score per Topic - {selected_student}",
                        color_discrete_sequence=px.colors.qualitative.Set2,
                    )
                    fig_student.update_layout(
                        height=350,
                        margin=dict(l=10, r=10, t=40, b=10),
                        xaxis_tickangle=-30,
                    )
                    st.plotly_chart(fig_student, use_container_width=True)

                # Student weekly trend
                student_weekly = student_data.groupby("Week")["Normalized_Score"].mean().reset_index()
                if not student_weekly.empty:
                    fig_weekly = px.line(
                        student_weekly,
                        x="Week",
                        y="Normalized_Score",
                        markers=True,
                        title=f"Weekly Trend - {selected_student}",
                    )
                    fig_weekly.update_layout(
                        height=300,
                        margin=dict(l=10, r=10, t=40, b=10),
                        yaxis=dict(range=[0, 105]),
                    )
                    st.plotly_chart(fig_weekly, use_container_width=True)
    else:
        st.warning("Data tidak cukup untuk prediksi readiness.")


# =============================================================================
# MAIN APP
# =============================================================================

def main():
    # Header
    st.markdown("""
    <div class="dashboard-header">
        <h1>🎓 Recap Intelligence 2.0</h1>
        <p>OOP Grade Intelligence Dashboard — Monitor, Analyze, Predict Student Performance</p>
    </div>
    """, unsafe_allow_html=True)

    # Load data and render sidebar
    filtered_df, anonymize = render_sidebar()

    if filtered_df.empty:
        st.info("👈 Pilih sumber data di sidebar untuk memulai.")
        st.markdown("""
        ### Cara Menggunakan:
        1. Data akan otomatis ter-load dari folder `data/` jika tersedia
        2. Atau upload file CSV secara manual
        3. Gunakan filter di sidebar untuk memfokuskan analisis
        4. Toggle **Mode Anonim** untuk presentasi

        ### Tabs:
        - **Overview**: KPI dan Mastery Heatmap
        - **Behavior & Integrity**: Deteksi anomali dan partisipasi
        - **Curriculum Insight**: Trend, gap analysis, dan benchmark
        - **Predictive & Student**: Prediksi risiko dan detail mahasiswa
        """)
        return

    # Main content tabs
    tab1, tab2, tab3, tab4 = st.tabs([
        "📈 Overview",
        "🔍 Behavior & Integrity",
        "📚 Curriculum Insight",
        "🎯 Predictive & Student Detail",
    ])

    with tab1:
        render_overview(filtered_df)
    with tab2:
        render_behavior(filtered_df)
    with tab3:
        render_curriculum(filtered_df)
    with tab4:
        render_predictive(filtered_df, anonymize)


if __name__ == "__main__":
    main()

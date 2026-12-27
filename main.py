import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import pickle
import io
import numpy as np

from modules.data_quality import detect_data_issues
from modules.cleaning_strategy import generate_cleaning_strategies
from modules.repair_intelligence_agent import run_autonomous_repair
from modules.validation_agent import (
    validate_cleaned_dataset,
    calculate_quality_summary
)
from modules.ml_readiness import analyze_ml_readiness
from modules.feature_analysis import analyze_features
from modules.ml_preprocessing import prepare_ml_data
from modules.model_training_agent import train_and_evaluate_models
from modules.model_explainability_agent import explain_model
from modules.model_packaging_agent import (
    package_trained_model,
    predict_with_package
)


# ==================================================
# PAGE CONFIGURATION
# ==================================================

st.set_page_config(
    page_title="CleanFlow AI",
    page_icon="🧹",
    layout="wide"
)


# ==================================================
# PROFESSIONAL THEME
# ==================================================

st.markdown("""
<style>
    :root {
        --navy:#14213d;
        --blue:#2563eb;
        --cyan:#0891b2;
        --purple:#7c3aed;
    }

    .stApp {
        background:
        radial-gradient(circle at 8% 0%,#e7f0ff 0,transparent 28%),
        linear-gradient(135deg,#f7f9ff 0%,#f3f6fc 52%,#eef7fb 100%);
    }

    [data-testid="stHeader"] {
        background:rgba(255,255,255,.72);
    }

    [data-testid="stSidebar"] {
        background:linear-gradient(
            180deg,#101c36 0%,#173b68 56%,#174e68 100%
        );
    }

    [data-testid="stSidebar"] * {
        color:#f4f8ff !important;
    }

    [data-testid="stSidebar"] [data-testid="stRadio"] label {
        background:rgba(255,255,255,.075);
        border:1px solid rgba(255,255,255,.11);
        border-radius:11px;
        padding:8px 11px;
        margin:4px 0;
    }

    .main-title {
        font-size:2.55rem;
        font-weight:850;
        letter-spacing:-1.3px;
        background:linear-gradient(90deg,#1d4ed8,#0891b2,#7c3aed);
        -webkit-background-clip:text;
        -webkit-text-fill-color:transparent;
        margin-bottom:.1rem;
    }

    .main-subtitle {
        color:#52647d;
        font-size:1.04rem;
        margin-top:0;
    }

    .workspace-banner {
        padding:17px 20px;
        border-radius:17px;
        color:white;
        margin:12px 0 20px 0;
        box-shadow:0 9px 25px rgba(30,64,110,.12);
    }

    .workspace-banner.cleaning {
        background:linear-gradient(105deg,#1d4ed8,#0891b2);
    }

    .workspace-banner.ml {
        background:linear-gradient(105deg,#6d28d9,#2563eb);
    }

    .workspace-banner.overview {
        background:linear-gradient(105deg,#334155,#475569);
    }

    .workspace-banner .eyebrow {
        font-size:.72rem;
        font-weight:800;
        letter-spacing:1.6px;
        opacity:.84;
    }

    .workspace-banner .headline {
        font-size:1.35rem;
        font-weight:800;
        margin-top:3px;
    }

    .workspace-banner .detail {
        font-size:.91rem;
        opacity:.9;
        margin-top:3px;
    }

    div[data-testid="stMetric"] {
        background:linear-gradient(145deg,#fff 0%,#f8fbff 100%);
        border:1px solid #dce7f5;
        padding:15px 16px;
        border-radius:15px;
        box-shadow:0 4px 15px rgba(31,57,91,.06);
    }

    div[data-testid="stMetricLabel"] {
        color:#53657d;
        font-weight:600;
    }

    div[data-testid="stMetricValue"] {
        color:#173b68;
        font-weight:800;
    }

    div[data-testid="stExpander"] {
        background:rgba(255,255,255,.9);
        border:1px solid #dce7f5;
        border-radius:13px;
    }

    div.stButton > button,
    div.stDownloadButton > button {
        border-radius:11px;
        font-weight:700;
        min-height:2.75rem;
        border:1px solid #bfd0e5;
    }

    div.stButton > button[kind="primary"],
    div.stDownloadButton > button[kind="primary"] {
        background:linear-gradient(90deg,#2563eb,#0891b2);
        color:white;
        border:0;
    }

    [data-testid="stDataFrame"] {
        border:1px solid #dce7f5;
        border-radius:13px;
        overflow:hidden;
        background:white;
    }

    h1,h2,h3 {
        color:#172b4d;
        letter-spacing:-.35px;
    }

    h2 {
        padding-bottom:5px;
        border-bottom:2px solid #e3ecf7;
    }

    [data-testid="stAlert"] {
        border-radius:12px;
    }

    hr {
        border-color:#dce6f2;
    }
</style>
""", unsafe_allow_html=True)


# ==================================================
# SESSION STATE
# ==================================================

defaults = {
    "dataset": None,
    "dataset_name": None,

    # Dataset A: Autonomous Repair Output
    "cleaned_dataset": None,
    "repair_audit": None,
    "repair_summary": None,
    "repair_dataset_name": None,

    # Dataset B: Data Ordering & Organization Output
    "organized_dataset": None,
    "organization_audit": None,
    "organization_summary": None,
    "organization_source_name": None,

    # Machine Learning input selection
    "ml_dataset_source_selector": "Dataset A - Autonomous Repair Output",
    "ml_dataset_source_active": "Dataset A - Autonomous Repair Output",

    # ML results
    "ml_target_column": None,
    "ml_readiness_report": None,
    "ml_readiness_summary": None,

    "feature_analysis_report": None,
    "feature_analysis_summary": None,
    "feature_analysis_target": None,

    "preprocessing_results": None,
    "preprocessing_target": None,
    "preprocessing_test_size": None,

    "model_training_results": None,
    "model_training_target": None,
    "model_training_task": None,

    "explainability_results": None,
    "explainability_model_name": None,

    "model_package_results": None
}

for key, value in defaults.items():
    if key not in st.session_state:
        st.session_state[key] = value


# ==================================================
# HELPER FUNCTIONS
# ==================================================

def dataframe_csv_bytes(df):
    return df.to_csv(index=False).encode("utf-8")


def get_dense_array(data):
    if hasattr(data, "toarray"):
        return data.toarray()
    return np.asarray(data)


def get_dataset():
    df = st.session_state.dataset

    if df is None:
        st.warning("Please upload a dataset first.")
        st.info("Go to Upload Dataset to get started.")
        return None

    return df


def reset_ml_workflow():
    """Clear all ML results when the ML input dataset changes."""

    ml_keys = [
        "ml_target_column",
        "ml_readiness_report",
        "ml_readiness_summary",
        "feature_analysis_report",
        "feature_analysis_summary",
        "feature_analysis_target",
        "preprocessing_results",
        "preprocessing_target",
        "preprocessing_test_size",
        "model_training_results",
        "model_training_target",
        "model_training_task",
        "explainability_results",
        "explainability_model_name",
        "model_package_results"
    ]

    for key in ml_keys:
        st.session_state[key] = None


def reset_organization():
    """Remove Dataset B when Dataset A is replaced."""

    st.session_state.organized_dataset = None
    st.session_state.organization_audit = None
    st.session_state.organization_summary = None
    st.session_state.organization_source_name = None


def reset_cleaning_outputs():
    """Clear all cleaning outputs after a new upload."""

    st.session_state.cleaned_dataset = None
    st.session_state.repair_audit = None
    st.session_state.repair_summary = None
    st.session_state.repair_dataset_name = None

    reset_organization()
    reset_ml_workflow()

    st.session_state.ml_dataset_source_selector = (
        "Dataset A - Autonomous Repair Output"
    )
    st.session_state.ml_dataset_source_active = (
        "Dataset A - Autonomous Repair Output"
    )


def get_ml_dataset():
    """
    Return the dataset selected in the ML workspace.
    The original uploaded dataset is never used here.
    """

    source = st.session_state.ml_dataset_source_active

    if source == "Dataset B - Data Ordering Output":
        df = st.session_state.organized_dataset
        source_name = "Dataset B - Data Ordering & Organization"
    else:
        df = st.session_state.cleaned_dataset
        source_name = "Dataset A - Autonomous Data Repair"

    if df is None:
        st.warning(
            "The selected cleaned dataset is not available yet."
        )
        st.info(
            "Go to Data Cleaning and complete the required cleaning stages."
        )
        return None

    st.caption(
        f"ML input: {source_name} | "
        f"{df.shape[0]:,} rows × {df.shape[1]:,} columns"
    )

    return df


def sort_complete_rows(df, sort_columns, ascending_values, na_position):
    """
    Sort complete records without separating column values.

    Stable sorting is applied from the last selected sort column
    to the first selected sort column. All values in each row
    remain together.
    """

    result = df.copy(deep=True)

    if not sort_columns:
        return result

    if len(sort_columns) != len(ascending_values):
        raise ValueError("Sorting configuration is invalid.")

    for column in sort_columns:
        if column not in result.columns:
            raise ValueError(f"Column not found: {column}")

    # Repeated stable sorting preserves the correct multi-column priority.
    for column, ascending in reversed(
        list(zip(sort_columns, ascending_values))
    ):
        result = result.sort_values(
            by=column,
            ascending=ascending,
            na_position=na_position,
            kind="stable"
        )

    return result


def organize_dataset(
    source_df,
    sort_columns,
    ascending_values,
    na_position,
    display_columns
):
    """
    Create Dataset B from Dataset A.

    Sorting moves entire rows together.
    Display ordering changes only column order.
    No rows or columns are intentionally removed.
    """

    result = source_df.copy(deep=True)

    result = sort_complete_rows(
        result,
        sort_columns,
        ascending_values,
        na_position
    )

    # Keep every column. Selected columns come first in the requested order.
    requested_columns = list(display_columns or [])
    remaining_columns = [
        col for col in result.columns
        if col not in requested_columns
    ]

    final_columns = requested_columns + remaining_columns

    result = result.loc[:, final_columns].copy(deep=True)

    return result


def render_ml_dataset_selector():
    """
    Show one ML source selector across every ML page.
    Changing the source clears all old ML results.
    """

    dataset_a = st.session_state.cleaned_dataset
    dataset_b = st.session_state.organized_dataset

    options = []

    if dataset_a is not None:
        options.append("Dataset A - Autonomous Repair Output")

    if dataset_b is not None:
        options.append("Dataset B - Data Ordering Output")

    if not options:
        st.warning(
            "No cleaned dataset is available. Complete Autonomous Data Repair first."
        )
        return

    current = st.session_state.ml_dataset_source_selector

    if current not in options:
        current = options[0]
        st.session_state.ml_dataset_source_selector = current

    st.subheader("Select ML Input Dataset")

    selected = st.selectbox(
        "Choose which cleaned dataset the ML workflow should use",
        options=options,
        key="ml_dataset_source_selector"
    )

    previous = st.session_state.ml_dataset_source_active

    if selected != previous:
        reset_ml_workflow()
        st.session_state.ml_dataset_source_active = selected

        st.success(
            "ML input changed. Previous ML results have been cleared. "
            "Run the ML stages again using the newly selected dataset."
        )

    if selected == "Dataset A - Autonomous Repair Output":
        st.caption(
            "Dataset A is the output of Autonomous Data Repair & Exception Intelligence."
        )
    else:
        st.caption(
            "Dataset B is the output of Data Ordering & Organization, created from Dataset A."
        )


# ==================================================
# HEADER
# ==================================================

st.markdown(
    "<div class='main-title'>🧹 CleanFlow AI</div>",
    unsafe_allow_html=True
)

st.markdown(
    "<div class='main-subtitle'>Two Separate Workspaces: "
    "Data Cleaning and Machine Learning</div>",
    unsafe_allow_html=True
)

st.write(
    "A guided workspace to inspect, improve and validate your data — "
    "then build machine-learning models using one of the cleaned datasets."
)

st.divider()


# ==================================================
# SIDEBAR NAVIGATION
# ==================================================

st.sidebar.markdown(
    "<div style='font-size:1.45rem;font-weight:800;padding:6px 2px;'>"
    "🧹 CleanFlow AI</div>"
    "<div style='font-size:0.78rem;opacity:0.82;margin-bottom:14px;'>"
    "DATA QUALITY • ML INTELLIGENCE</div>",
    unsafe_allow_html=True
)

workspace = st.sidebar.radio(
    "SELECT WORKSPACE",
    ["Overview", "Data Cleaning", "Machine Learning"],
    key="workspace_navigation"
)

if workspace == "Overview":
    menu = "Final Project Intelligence Dashboard"

elif workspace == "Data Cleaning":

    st.sidebar.markdown("---")
    st.sidebar.markdown("**DATA CLEANING WORKFLOW**")

    cleaning_page = st.sidebar.radio(
        "Cleaning stages",
        [
            "Upload Dataset",
            "Data Profiling",
            "Data Quality Report",
            "Smart Cleaning Strategies",
            "Autonomous Data Repair & Exception Intelligence",
            "Data Ordering & Organization",
            "Data Validation",
            "Final Cleaned Dataset"
        ],
        key="cleaning_navigation"
    )

    menu = cleaning_page

else:

    st.sidebar.markdown("---")
    st.sidebar.markdown("**MACHINE LEARNING WORKFLOW**")

    menu = st.sidebar.radio(
        "ML stages",
        [
            "ML Readiness & Leakage Detection",
            "Smart Feature Analysis",
            "Automated ML Preprocessing",
            "Automated Model Training",
            "Automated Model Explainability",
            "Model Packaging & Prediction"
        ],
        key="ml_navigation"
    )


# ==================================================
# WORKSPACE BANNERS
# ==================================================

if workspace == "Data Cleaning":

    st.markdown(
        "<div class='workspace-banner cleaning'>"
        "<div class='eyebrow'>WORKSPACE 01 · DATA QUALITY</div>"
        "<div class='headline'>Data Cleaning Pipeline</div>"
        "<div class='detail'>Upload, inspect, clean, organize and validate "
        "your data. The final module displays both cleaned datasets.</div>"
        "</div>",
        unsafe_allow_html=True
    )

elif workspace == "Machine Learning":

    st.markdown(
        "<div class='workspace-banner ml'>"
        "<div class='eyebrow'>WORKSPACE 02 · MODEL INTELLIGENCE</div>"
        "<div class='headline'>Machine Learning Pipeline</div>"
        "<div class='detail'>Choose Dataset A or Dataset B. Every ML stage "
        "uses only the selected cleaned dataset.</div>"
        "</div>",
        unsafe_allow_html=True
    )

else:

    st.markdown(
        "<div class='workspace-banner overview'>"
        "<div class='eyebrow'>PROJECT CONTROL CENTER</div>"
        "<div class='headline'>CleanFlow AI Overview</div>"
        "<div class='detail'>Monitor the independent Data Cleaning and "
        "Machine Learning workflows.</div>"
        "</div>",
        unsafe_allow_html=True
    )


# ==================================================
# ML INPUT SELECTOR
# Displayed on every ML page, including training,
# explainability and packaging.
# ==================================================

if workspace == "Machine Learning":
    render_ml_dataset_selector()


# ==================================================
# DASHBOARD
# ==================================================

if menu == "Final Project Intelligence Dashboard":

    st.header("Final Project Intelligence Dashboard")

    st.write(
        "A consolidated view of data quality, cleaning progress, "
        "ML readiness, model evaluation and deployment."
    )

    df = st.session_state.dataset

    if df is None:

        st.info("No dataset uploaded yet.")

        st.markdown("""
        ### Getting Started

        1. Upload a CSV or Excel dataset.
        2. Review profiling and data quality findings.
        3. Run Autonomous Data Repair.
        4. Organize the repaired dataset if required.
        5. Validate the cleaned dataset.
        6. Select Dataset A or Dataset B in Machine Learning.
        7. Run ML readiness and feature analysis.
        8. Prepare training and testing data.
        9. Train and compare models.
        10. Review explainability and package the model.
        """)

    else:

        st.success(f"Currently analyzing: {st.session_state.dataset_name}")

        st.subheader("1. Original Dataset Overview")

        c1, c2, c3, c4 = st.columns(4)

        total_cells = int(df.shape[0] * df.shape[1])
        missing_cells = int(df.isnull().sum().sum())

        completeness = (
            round(100 * (total_cells - missing_cells) / total_cells, 1)
            if total_cells else 0.0
        )

        c1.metric("Total Rows", df.shape[0])
        c2.metric("Total Columns", df.shape[1])
        c3.metric("Missing Cells", missing_cells)
        c4.metric("Completeness", f"{completeness}%")

        with st.expander("Original dataset preview"):
            st.dataframe(df.head(10), use_container_width=True)

        st.divider()

        st.subheader("2. Data Quality")

        try:
            issues = detect_data_issues(df)
            issue_count = len(issues) if issues is not None else 0

            high_count = (
                int((issues["Severity"] == "High").sum())
                if issue_count and "Severity" in issues.columns else 0
            )

            medium_count = (
                int((issues["Severity"] == "Medium").sum())
                if issue_count and "Severity" in issues.columns else 0
            )

            low_count = (
                int((issues["Severity"] == "Low").sum())
                if issue_count and "Severity" in issues.columns else 0
            )

            q1, q2, q3, q4 = st.columns(4)

            q1.metric("Issue Records", issue_count)
            q2.metric("High Severity", high_count)
            q3.metric("Medium Severity", medium_count)
            q4.metric("Low Severity", low_count)

            if issue_count:
                st.dataframe(
                    issues,
                    use_container_width=True,
                    hide_index=True
                )
            else:
                st.success("No supported data-quality issues were detected.")

        except Exception as e:
            st.warning(f"Could not summarize data-quality findings: {e}")

        st.divider()

        st.subheader("3. Cleaning Outputs")

        dataset_a = st.session_state.cleaned_dataset
        dataset_b = st.session_state.organized_dataset

        if dataset_a is None:
            st.info("Autonomous Data Repair has not been run yet.")
        else:
            a1, a2, a3 = st.columns(3)
            a1.metric("Dataset A Rows", len(dataset_a))
            a2.metric("Dataset A Columns", len(dataset_a.columns))
            a3.metric(
                "Dataset A Missing Cells",
                int(dataset_a.isna().sum().sum())
            )

        if dataset_b is None:
            st.info("Dataset B has not been generated yet.")
        else:
            b1, b2, b3 = st.columns(3)
            b1.metric("Dataset B Rows", len(dataset_b))
            b2.metric("Dataset B Columns", len(dataset_b.columns))
            b3.metric(
                "Dataset B Missing Cells",
                int(dataset_b.isna().sum().sum())
            )

        if dataset_a is not None and dataset_b is not None:
            st.caption(
                "Dataset B is a separate organized copy of Dataset A. "
                "Dataset A remains unchanged."
            )

        st.divider()

        st.subheader("4. Machine Learning Progress")

        readiness_report = st.session_state.ml_readiness_report

        if readiness_report is None:
            st.info("ML readiness analysis has not been run yet.")
        else:
            try:
                counts = readiness_report["Status"].value_counts()

                r1, r2, r3 = st.columns(3)
                r1.metric("Passed", int(counts.get("Passed", 0)))
                r2.metric("Warnings", int(counts.get("Warning", 0)))
                r3.metric(
                    "Review Required",
                    int(
                        counts.get("Not Checked", 0)
                        + counts.get("Needs Review", 0)
                    )
                )
            except Exception as e:
                st.warning(f"Could not summarize ML readiness: {e}")

        st.subheader("5. Feature Risk Analysis")

        feature_report = st.session_state.feature_analysis_report
        feature_summary = st.session_state.feature_analysis_summary

        if feature_report is None:
            st.info("Smart Feature Analysis has not been run yet.")
        else:
            try:
                f1, f2, f3, f4 = st.columns(4)

                f1.metric(
                    "Total Features",
                    feature_summary.get("total_features", len(feature_report))
                )
                f2.metric("High Risk", feature_summary.get("high_risk", 0))
                f3.metric("Medium Risk", feature_summary.get("medium_risk", 0))
                f4.metric(
                    "Needs Preprocessing",
                    feature_summary.get("needs_preprocessing", 0)
                )

            except Exception as e:
                st.warning(f"Could not summarize feature analysis: {e}")

        st.divider()

        st.subheader("6. ML Preprocessing")

        prep = st.session_state.preprocessing_results

        if prep is None:
            st.info("ML preprocessing has not been completed.")
        else:
            ps = prep.get("summary", {})

            p1, p2, p3, p4 = st.columns(4)

            p1.metric("Usable Rows", ps.get("processed_rows", "—"))
            p2.metric("Training Rows", ps.get("training_rows", "—"))
            p3.metric("Testing Rows", ps.get("testing_rows", "—"))
            p4.metric("Prepared Features", ps.get("generated_features", "—"))

            st.caption(
                f"Target: {ps.get('target_column', 'Not available')}"
            )

        st.subheader("7. Model Evaluation")

        model_results = st.session_state.model_training_results

        if model_results is None:
            st.info("Model training has not been completed.")
        else:
            try:
                ms = model_results.get("summary", {})

                m1, m2, m3 = st.columns(3)

                m1.metric("Best Model", ms.get("Best Model", "Not available"))
                m2.metric("Task", ms.get("Task Type", "Not available"))
                m3.metric("Best Metric", ms.get("Best Metric", "Not available"))

                st.metric(
                    "Best Score",
                    ms.get("Best Score", "Not available")
                )

                with st.expander("View model comparison"):
                    st.dataframe(
                        model_results.get("results"),
                        use_container_width=True,
                        hide_index=True
                    )

            except Exception as e:
                st.warning(f"Could not summarize model evaluation: {e}")

        st.subheader("8. Explainability")

        explanation = st.session_state.explainability_results

        if explanation is None:
            st.info("Model explainability report has not been generated.")
        else:
            try:
                es = explanation.get("summary", {})

                e1, e2, e3 = st.columns(3)

                e1.metric("Explained Features", es.get("explained_features", "—"))
                e2.metric("Top Feature", es.get("top_feature", "—"))
                e3.metric("Reliability", es.get("reliability", "—"))

            except Exception as e:
                st.warning(f"Could not summarize explainability: {e}")

        st.subheader("9. Model Packaging")

        package_result = st.session_state.model_package_results

        if package_result and package_result.get("success"):

            package = package_result.get("package", {})

            st.success("Reusable model package has been created.")

            z1, z2, z3 = st.columns(3)

            z1.metric("Packaged Model", package.get("model_name", "—"))
            z2.metric("Target", package.get("target_column", "—"))
            z3.metric(
                "Prepared Features",
                len(package.get("feature_names", []))
            )

        else:
            st.info("A reusable model package has not been created yet.")

        st.divider()

        completed_sections = [
            st.session_state.dataset is not None,
            st.session_state.cleaned_dataset is not None,
            st.session_state.organized_dataset is not None,
            st.session_state.ml_readiness_report is not None,
            st.session_state.feature_analysis_report is not None,
            st.session_state.preprocessing_results is not None,
            st.session_state.model_training_results is not None,
            st.session_state.explainability_results is not None,
            bool(package_result and package_result.get("success"))
        ]

        st.subheader("10. Workflow Completion")

        st.progress(
            sum(completed_sections) / len(completed_sections)
        )

        st.caption(
            f"{sum(completed_sections)} of {len(completed_sections)} "
            "workflow milestones have results in this session."
        )


# ==================================================
# UPLOAD DATASET
# ==================================================

elif menu == "Upload Dataset":

    st.header("Upload Dataset")

    uploaded_file = st.file_uploader(
        "Choose a CSV or Excel dataset",
        type=["csv", "xlsx", "xls"]
    )

    if uploaded_file is not None:

        try:
            if uploaded_file.name.lower().endswith(".csv"):
                df = pd.read_csv(uploaded_file)
            else:
                df = pd.read_excel(uploaded_file)

            st.session_state.dataset = df.copy(deep=True)
            st.session_state.dataset_name = uploaded_file.name

            reset_cleaning_outputs()

            st.success("Dataset uploaded successfully!")

            c1, c2, c3 = st.columns(3)

            c1.metric("Rows", df.shape[0])
            c2.metric("Columns", df.shape[1])
            c3.metric(
                "Missing Cells",
                int(df.isna().sum().sum())
            )

            st.subheader("Original Dataset Preview")

            st.dataframe(
                df.head(20),
                use_container_width=True
            )

            st.info(
                "Your original uploaded dataset is stored separately. "
                "Cleaning and organization create separate copies."
            )

        except Exception as e:
            st.error(f"Unable to read dataset: {e}")


# ==================================================
# DATA PROFILING
# ==================================================

elif menu == "Data Profiling":

    st.header("Data Profiling")

    df = get_dataset()

    if df is not None:

        c1, c2, c3, c4 = st.columns(4)

        c1.metric("Total Rows", df.shape[0])
        c2.metric("Total Columns", df.shape[1])
        c3.metric("Missing Values", int(df.isna().sum().sum()))
        c4.metric("Duplicate Rows", int(df.duplicated().sum()))

        st.divider()

        st.subheader("Column Information")

        column_info = pd.DataFrame({
            "Column": df.columns,
            "Data Type": df.dtypes.astype(str).values,
            "Missing Values": df.isna().sum().values,
            "Unique Values": df.nunique().values
        })

        st.dataframe(
            column_info,
            use_container_width=True
        )

        st.subheader("Numerical Summary")

        numerical_df = df.select_dtypes(include="number")

        if not numerical_df.empty:
            st.dataframe(
                numerical_df.describe(),
                use_container_width=True
            )
        else:
            st.info("No numerical columns found.")

        st.subheader("Categorical Summary")

        categorical_df = df.select_dtypes(
            include=["object", "category"]
        )

        if not categorical_df.empty:

            for column in categorical_df.columns:

                with st.expander(f"{column} - Value Counts"):

                    st.dataframe(
                        df[column].value_counts(
                            dropna=False
                        ).reset_index(),
                        use_container_width=True
                    )


# ==================================================
# DATA QUALITY REPORT
# ==================================================

elif menu == "Data Quality Report":

    st.header("Intelligent Data Quality Report")

    st.write(
        "Analyze your original dataset for common data-quality problems."
    )

    df = get_dataset()

    if df is not None:

        issues = detect_data_issues(df)

        c1, c2, c3 = st.columns(3)

        c1.metric("Total Rows", df.shape[0])
        c2.metric("Total Columns", df.shape[1])
        c3.metric("Detected Issue Types", len(issues))

        st.divider()

        if issues.empty:

            st.success("No supported data quality issues detected.")

        else:

            st.subheader("Detected Problems")

            st.dataframe(
                issues,
                use_container_width=True,
                hide_index=True
            )

            st.subheader("Issue Severity")

            severity_counts = (
                issues["Severity"]
                .value_counts()
                .reindex(["High", "Medium", "Low"], fill_value=0)
            )

            fig, ax = plt.subplots()
            severity_counts.plot(kind="bar", ax=ax)

            ax.set_xlabel("Severity")
            ax.set_ylabel("Number of Issue Types")
            ax.set_title("Detected Issues by Severity")

            st.pyplot(fig)
            plt.close(fig)

            st.subheader("Recommended Actions")

            for _, issue in issues.iterrows():

                with st.expander(
                    f"{issue['Issue']} - {issue['Column']}"
                ):

                    st.write(f"**Affected count:** {issue['Count']}")
                    st.write(f"**Severity:** {issue['Severity']}")
                    st.write(
                        f"**Recommendation:** {issue['Recommendation']}"
                    )

        st.info(
            "Detection only. The original dataset has not been modified."
        )


# ==================================================
# SMART CLEANING STRATEGIES
# ==================================================

elif menu == "Smart Cleaning Strategies":

    st.header("Smart Cleaning Strategy Agent")

    st.write(
        "Compare possible cleaning approaches and understand "
        "the recommended method, explanation and risks."
    )

    df = get_dataset()

    if df is not None:

        strategies = generate_cleaning_strategies(df)

        c1, c2, c3 = st.columns(3)

        c1.metric("Total Rows", df.shape[0])
        c2.metric("Total Columns", df.shape[1])
        c3.metric("Strategies Generated", len(strategies))

        st.divider()

        if strategies.empty:

            st.success("No supported cleaning strategies required.")

        else:

            st.subheader("Cleaning Strategy Recommendations")

            st.dataframe(
                strategies[
                    [
                        "Column",
                        "Problem",
                        "Recommended Strategy"
                    ]
                ],
                use_container_width=True,
                hide_index=True
            )

            st.subheader("Detailed Strategy Comparison")

            for _, strategy in strategies.iterrows():

                with st.expander(
                    f"{strategy['Problem']} - {strategy['Column']}"
                ):

                    st.write(
                        "**Available Strategies:** "
                        + str(strategy["Available Strategies"])
                    )

                    st.success(
                        "Recommended: "
                        + str(strategy["Recommended Strategy"])
                    )

                    st.write("**Reason:** " + str(strategy["Reason"]))

                    st.write(
                        "**Alternative Information:** "
                        + str(strategy["Alternative Values"])
                    )

                    st.warning(
                        "Potential Risk: " + str(strategy["Risk"])
                    )

        st.info(
            "Recommendations only. No original values are changed."
        )


# ==================================================
# AUTONOMOUS DATA REPAIR & EXCEPTION INTELLIGENCE
# ==================================================

elif menu == "Autonomous Data Repair & Exception Intelligence":

    st.header("Autonomous Data Repair & Exception Intelligence Agent")

    st.write(
        "The agent autonomously cleans the uploaded dataset without "
        "manual approval, permission requests or a review queue."
    )

    df = get_dataset()

    if df is not None:

        st.info(
            "The agent creates Dataset A. It does not modify your original "
            "upload. Dataset B will be created separately in the next module."
        )

        stale = (
            st.session_state.repair_dataset_name is not None
            and st.session_state.repair_dataset_name
            != st.session_state.dataset_name
        )

        if stale:
            st.session_state.cleaned_dataset = None
            st.session_state.repair_audit = None
            st.session_state.repair_summary = None
            st.session_state.repair_dataset_name = None
            reset_organization()
            reset_ml_workflow()

        if st.button(
            "Clean Dataset Automatically",
            type="primary",
            use_container_width=True
        ):

            try:

                with st.spinner(
                    "Autonomous agent is analyzing and cleaning your dataset..."
                ):

                    cleaned_df, audit_df, summary = run_autonomous_repair(
                        df.copy(deep=True)
                    )

                # Store Dataset A independently.
                st.session_state.cleaned_dataset = cleaned_df.copy(deep=True)
                st.session_state.repair_audit = audit_df
                st.session_state.repair_summary = summary
                st.session_state.repair_dataset_name = (
                    st.session_state.dataset_name
                )

                # Dataset B must be regenerated from the new Dataset A.
                reset_organization()

                # Old ML results must not be reused.
                reset_ml_workflow()

                st.session_state.ml_dataset_source_selector = (
                    "Dataset A - Autonomous Repair Output"
                )
                st.session_state.ml_dataset_source_active = (
                    "Dataset A - Autonomous Repair Output"
                )

                st.success("Autonomous cleaning completed.")
                st.rerun()

            except Exception as e:
                st.error(f"Automatic cleaning failed: {e}")

        cleaned_df = st.session_state.cleaned_dataset

        result_is_current = (
            cleaned_df is not None
            and st.session_state.repair_dataset_name
            == st.session_state.dataset_name
        )

        if result_is_current:

            summary = st.session_state.repair_summary or {}

            st.success("Dataset A has been generated successfully.")

            st.subheader("Dataset A - Cleaning Results")

            c1, c2, c3, c4 = st.columns(4)

            c1.metric(
                "Original Rows",
                summary.get("original_rows", len(df))
            )

            c2.metric(
                "Final Rows",
                summary.get("final_rows", len(cleaned_df))
            )

            c3.metric(
                "Empty Rows Removed",
                summary.get("removed_empty_rows", 0)
            )

            c4.metric(
                "Empty Columns Removed",
                summary.get("removed_empty_columns", 0)
            )

            c5, c6, c7 = st.columns(3)

            c5.metric(
                "Original Columns",
                summary.get("original_columns", len(df.columns))
            )

            c6.metric(
                "Final Columns",
                summary.get("final_columns", len(cleaned_df.columns))
            )

            c7.metric(
                "Remaining Missing Cells",
                summary.get(
                    "remaining_missing_cells",
                    int(cleaned_df.isna().sum().sum())
                )
            )

            st.subheader("Dataset A Preview")

            st.dataframe(
                cleaned_df,
                use_container_width=True,
                height=450
            )

            st.download_button(
                "Download Dataset A - Autonomous Repair Output",
                data=dataframe_csv_bytes(cleaned_df),
                file_name="cleanflow_dataset_A_autonomous_repair.csv",
                mime="text/csv",
                type="primary",
                use_container_width=True
            )

            st.success(
                "Dataset A is saved separately. Continue to "
                "Data Ordering & Organization to create Dataset B."
            )

        else:

            st.info(
                "Click Clean Dataset Automatically to generate Dataset A."
            )


# ==================================================
# DATA ORDERING & ORGANIZATION
# ==================================================

elif menu == "Data Ordering & Organization":

    st.header("Data Ordering & Organization")

    st.write(
        "Sort complete records using one or multiple columns and change "
        "the display order of columns without changing their values."
    )

    dataset_a = st.session_state.cleaned_dataset

    if dataset_a is None:

        st.warning("Dataset A is not available yet.")

        st.info(
            "First run Autonomous Data Repair & Exception Intelligence "
            "to generate Dataset A."
        )

    else:

        st.success(
            "Dataset A is available. Your organization settings will create "
            "a separate Dataset B. Dataset A will remain unchanged."
        )

        st.subheader("Dataset A Overview")

        c1, c2, c3 = st.columns(3)

        c1.metric("Rows", dataset_a.shape[0])
        c2.metric("Columns", dataset_a.shape[1])
        c3.metric(
            "Missing Cells",
            int(dataset_a.isna().sum().sum())
        )

        st.dataframe(
            dataset_a.head(10),
            use_container_width=True,
            hide_index=True
        )

        st.divider()

        st.subheader("1. Sort Complete Rows")

        st.write(
            "Choose one or more columns. The application sorts entire rows "
            "together, so every value stays connected to its original record."
        )

        sort_columns = st.multiselect(
            "Select sorting column(s)",
            options=list(dataset_a.columns),
            help=(
                "The first selected column has the highest sorting priority. "
                "Additional columns are used to break ties."
            ),
            key="organization_sort_columns"
        )

        ascending_values = []

        if sort_columns:

            st.write("Choose the sorting direction for each selected column.")

            for i, column in enumerate(sort_columns):

                direction = st.selectbox(
                    f"Sorting direction for: {column}",
                    options=["Ascending", "Descending"],
                    key=f"organization_direction_{i}"
                )

                ascending_values.append(direction == "Ascending")

        else:

            st.caption(
                "No sorting column selected. The original row order will be preserved."
            )

        na_position_label = st.selectbox(
            "Where should missing values appear?",
            options=["Last", "First"],
            index=0,
            key="organization_na_position"
        )

        na_position = (
            "first" if na_position_label == "First" else "last"
        )

        st.divider()

        st.subheader("2. Change Column Display Order")

        st.write(
            "Select columns in the order you want them displayed. "
            "Any columns you leave unselected are automatically appended "
            "in their original order. No columns are deleted."
        )

        display_columns = st.multiselect(
            "Choose column display order",
            options=list(dataset_a.columns),
            default=list(dataset_a.columns),
            key="organization_display_columns"
        )

        st.caption(
            "The selected column order affects only the display order. "
            "It does not change any cell values."
        )

        st.divider()

        st.subheader("3. Apply Organization")

        apply_col, reset_col = st.columns(2)

        with apply_col:

            apply_organization = st.button(
                "Apply Data Ordering & Organization",
                type="primary",
                use_container_width=True
            )

        with reset_col:

            reset_organization_button = st.button(
                "Reset Organization to Dataset A",
                use_container_width=True
            )

        if apply_organization:

            try:

                organized_df = organize_dataset(
                    source_df=dataset_a,
                    sort_columns=sort_columns,
                    ascending_values=ascending_values,
                    na_position=na_position,
                    display_columns=display_columns
                )

                st.session_state.organized_dataset = (
                    organized_df.copy(deep=True)
                )

                st.session_state.organization_source_name = (
                    st.session_state.dataset_name
                )

                audit_rows = []

                if sort_columns:
                    for col, ascending in zip(
                        sort_columns,
                        ascending_values
                    ):
                        audit_rows.append({
                            "Operation": "Row Sorting",
                            "Column": str(col),
                            "Setting": (
                                "Ascending" if ascending else "Descending"
                            ),
                            "Explanation": (
                                "Complete rows were sorted together. "
                                "Column relationships were preserved."
                            )
                        })
                else:
                    audit_rows.append({
                        "Operation": "Row Sorting",
                        "Column": "None",
                        "Setting": "Original order",
                        "Explanation": "No row sorting was requested."
                    })

                audit_rows.append({
                    "Operation": "Missing Value Placement",
                    "Column": "Selected sort columns",
                    "Setting": na_position_label,
                    "Explanation": "Controls where missing sort values appear."
                })

                audit_rows.append({
                    "Operation": "Column Display Ordering",
                    "Column": "All columns",
                    "Setting": "Custom display order",
                    "Explanation": (
                        "Column display order changed. No columns or values "
                        "were intentionally removed."
                    )
                })

                st.session_state.organization_audit = pd.DataFrame(
                    audit_rows
                )

                st.session_state.organization_summary = {
                    "rows": len(organized_df),
                    "columns": len(organized_df.columns),
                    "sort_columns": [str(c) for c in sort_columns],
                    "row_sorting": (
                        "Applied" if sort_columns else "Not applied"
                    ),
                    "column_ordering": "Applied"
                }

                # Dataset B has changed, so old ML results are invalid.
                reset_ml_workflow()

                st.session_state.ml_dataset_source_selector = (
                    "Dataset A - Autonomous Repair Output"
                )
                st.session_state.ml_dataset_source_active = (
                    "Dataset A - Autonomous Repair Output"
                )

                st.success("Dataset B has been created successfully.")
                st.rerun()

            except Exception as e:

                st.error(
                    f"Data Ordering & Organization failed: {e}"
                )

        if reset_organization_button:

            st.session_state.organized_dataset = (
                dataset_a.copy(deep=True)
            )

            st.session_state.organization_source_name = (
                st.session_state.dataset_name
            )

            st.session_state.organization_summary = {
                "rows": len(dataset_a),
                "columns": len(dataset_a.columns),
                "sort_columns": [],
                "row_sorting": "Not applied",
                "column_ordering": "Original order"
            }

            st.session_state.organization_audit = pd.DataFrame([{
                "Operation": "Reset",
                "Column": "All columns",
                "Setting": "Original Dataset A order",
                "Explanation": (
                    "Dataset B was reset to a separate copy of Dataset A."
                )
            }])

            reset_ml_workflow()

            st.session_state.ml_dataset_source_selector = (
                "Dataset A - Autonomous Repair Output"
            )
            st.session_state.ml_dataset_source_active = (
                "Dataset A - Autonomous Repair Output"
            )

            st.success("Dataset B was reset to a copy of Dataset A.")
            st.rerun()

        # Display existing Dataset B, if available.
        dataset_b = st.session_state.organized_dataset

        if (
            dataset_b is not None
            and st.session_state.organization_source_name
            == st.session_state.dataset_name
        ):

            st.divider()

            st.success("Dataset B is available.")

            st.subheader("Dataset B - Organized Dataset")

            summary = st.session_state.organization_summary or {}

            b1, b2, b3 = st.columns(3)

            b1.metric("Rows", summary.get("rows", len(dataset_b)))
            b2.metric("Columns", summary.get("columns", len(dataset_b.columns)))
            b3.metric(
                "Missing Cells",
                int(dataset_b.isna().sum().sum())
            )

            st.dataframe(
                dataset_b,
                use_container_width=True,
                height=450
            )

            st.subheader("Organization Audit")

            audit = st.session_state.organization_audit

            if audit is not None:
                st.dataframe(
                    audit,
                    use_container_width=True,
                    hide_index=True
                )

            st.download_button(
                "Download Dataset B - Organized Output",
                data=dataframe_csv_bytes(dataset_b),
                file_name="cleanflow_dataset_B_organized.csv",
                mime="text/csv",
                type="primary",
                use_container_width=True
            )

            st.info(
                "Dataset A remains unchanged. Dataset B is a separate "
                "organized copy and can be selected independently in the "
                "Machine Learning workspace."
            )

        else:

            st.info(
                "Dataset B has not been created yet. Configure the sorting "
                "and column order, then click Apply Data Ordering & Organization."
            )


# ==================================================
# DATA VALIDATION
# Validation compares original data with Dataset A.
# ==================================================

elif menu == "Data Validation":

    st.header("Data Validation & Cleaning Accuracy Agent")

    st.write(
        "Compare the original and autonomously repaired datasets to check "
        "whether cleaning improved data quality while preserving unresolved exceptions."
    )

    original_df = get_dataset()

    if original_df is not None:

        cleaned_df = st.session_state.cleaned_dataset

        if cleaned_df is None:

            st.warning("Dataset A is not available yet.")

            st.info(
                "First visit Autonomous Data Repair & Exception Intelligence "
                "and run the repair agent."
            )

        else:

            st.subheader("Before-and-After Quality Summary")

            summary = calculate_quality_summary(
                original_df,
                cleaned_df
            )

            c1, c2, c3, c4 = st.columns(4)

            c1.metric(
                "Original Missing Cells",
                summary["Original Missing Cells"]
            )

            c2.metric(
                "Cleaned Missing Cells",
                summary["Cleaned Missing Cells"],
                delta=(
                    -summary["Missing Values Reduced"]
                    if summary["Missing Values Reduced"] != 0
                    else 0
                )
            )

            c3.metric(
                "Original Duplicate Rows",
                summary["Original Duplicate Rows"]
            )

            c4.metric(
                "Cleaned Duplicate Rows",
                summary["Cleaned Duplicate Rows"]
            )

            st.divider()

            st.subheader("Detailed Validation Results")

            validation_results = validate_cleaned_dataset(
                original_df,
                cleaned_df
            )

            st.dataframe(
                validation_results,
                use_container_width=True,
                hide_index=True
            )

            st.divider()

            st.subheader("Validation Status Summary")

            status_counts = validation_results["Status"].value_counts()

            v1, v2, v3 = st.columns(3)

            v1.metric("Passed", int(status_counts.get("Passed", 0)))
            v2.metric("Improved", int(status_counts.get("Improved", 0)))
            v3.metric(
                "Needs Attention",
                int(status_counts.get("Needs Attention", 0))
            )

            st.subheader("Validation Explanations")

            for _, result in validation_results.iterrows():

                with st.expander(str(result["Validation"])):

                    st.write(
                        "**Original Result:** "
                        + str(result["Original Result"])
                    )

                    st.write(
                        "**Cleaned Result:** "
                        + str(result["Cleaned Result"])
                    )

                    st.write("**Status:** " + str(result["Status"]))

                    st.write(
                        "**Explanation:** "
                        + str(result["Explanation"])
                    )

            if (
                validation_results["Status"]
                == "Needs Attention"
            ).any():

                st.warning(
                    "Some validation checks need attention. "
                    "Review the results before using the dataset."
                )

            else:

                st.success(
                    "No validation checks currently require attention. "
                    "Review unchanged issues and remaining missing values."
                )

            st.info(
                "Validation is a reporting process. It does not modify "
                "Dataset A or Dataset B."
            )

            st.download_button(
                "Download Validation Report (CSV)",
                data=dataframe_csv_bytes(validation_results),
                file_name="cleanflow_validation_report.csv",
                mime="text/csv"
            )


# ==================================================
# FINAL CLEANED DATASET
# Displays Dataset A and Dataset B separately.
# ==================================================

elif menu == "Final Cleaned Dataset":

    st.header("Final Cleaned Dataset")

    st.write(
        "The final output of the Data Cleaning workspace contains two "
        "separate datasets. Dataset A is the autonomous repair output. "
        "Dataset B is the organized output created from Dataset A."
    )

    original_df = get_dataset()

    dataset_a = st.session_state.cleaned_dataset
    dataset_b = st.session_state.organized_dataset

    if original_df is None:

        st.info("Upload a dataset to begin.")

    elif dataset_a is None:

        st.warning("Dataset A has not been generated yet.")

        st.info(
            "Run Autonomous Data Repair & Exception Intelligence first."
        )

    else:

        # ------------------------------
        # DATASET A
        # ------------------------------

        st.divider()

        st.subheader(
            "Dataset A - Autonomous Data Repair Output"
        )

        st.success("Dataset A is available.")

        a_cells = int(dataset_a.shape[0] * dataset_a.shape[1])
        a_missing = int(dataset_a.isna().sum().sum())

        a_completeness = (
            round(100 * (a_cells - a_missing) / a_cells, 1)
            if a_cells else 0.0
        )

        a1, a2, a3, a4 = st.columns(4)

        a1.metric("Rows", f"{dataset_a.shape[0]:,}")
        a2.metric("Columns", f"{dataset_a.shape[1]:,}")
        a3.metric("Missing Cells", f"{a_missing:,}")
        a4.metric("Completeness", f"{a_completeness}%")

        st.dataframe(
            dataset_a.head(50),
            use_container_width=True,
            hide_index=True
        )

        st.download_button(
            "Download Dataset A - Autonomous Repair",
            data=dataframe_csv_bytes(dataset_a),
            file_name="cleanflow_dataset_A_autonomous_repair.csv",
            mime="text/csv",
            type="primary",
            use_container_width=True
        )

        st.subheader("Dataset A Validation Snapshot")

        try:

            validation_a = validate_cleaned_dataset(
                original_df,
                dataset_a
            )

            counts_a = validation_a["Status"].value_counts()

            va1, va2, va3 = st.columns(3)

            va1.metric("Passed", int(counts_a.get("Passed", 0)))
            va2.metric("Improved", int(counts_a.get("Improved", 0)))
            va3.metric(
                "Needs Attention",
                int(counts_a.get("Needs Attention", 0))
            )

            with st.expander("View Dataset A validation report"):
                st.dataframe(
                    validation_a,
                    use_container_width=True,
                    hide_index=True
                )

        except Exception as e:
            st.warning(f"Could not create Dataset A validation snapshot: {e}")

        # ------------------------------
        # DATASET B
        # ------------------------------

        st.divider()

        st.subheader(
            "Dataset B - Data Ordering & Organization Output"
        )

        if (
            dataset_b is not None
            and st.session_state.organization_source_name
            == st.session_state.dataset_name
        ):

            st.success("Dataset B is available.")

            b_cells = int(dataset_b.shape[0] * dataset_b.shape[1])
            b_missing = int(dataset_b.isna().sum().sum())

            b_completeness = (
                round(100 * (b_cells - b_missing) / b_cells, 1)
                if b_cells else 0.0
            )

            b1, b2, b3, b4 = st.columns(4)

            b1.metric("Rows", f"{dataset_b.shape[0]:,}")
            b2.metric("Columns", f"{dataset_b.shape[1]:,}")
            b3.metric("Missing Cells", f"{b_missing:,}")
            b4.metric("Completeness", f"{b_completeness}%")

            st.dataframe(
                dataset_b.head(50),
                use_container_width=True,
                hide_index=True
            )

            st.download_button(
                "Download Dataset B - Organized Output",
                data=dataframe_csv_bytes(dataset_b),
                file_name="cleanflow_dataset_B_organized.csv",
                mime="text/csv",
                type="primary",
                use_container_width=True
            )

            st.subheader("Dataset A vs Dataset B")

            comparison = pd.DataFrame({
                "Property": [
                    "Rows",
                    "Columns",
                    "Missing Cells",
                    "Duplicate Rows"
                ],
                "Dataset A": [
                    len(dataset_a),
                    len(dataset_a.columns),
                    int(dataset_a.isna().sum().sum()),
                    int(dataset_a.duplicated().sum())
                ],
                "Dataset B": [
                    len(dataset_b),
                    len(dataset_b.columns),
                    int(dataset_b.isna().sum().sum()),
                    int(dataset_b.duplicated().sum())
                ]
            })

            st.dataframe(
                comparison,
                use_container_width=True,
                hide_index=True
            )

            audit = st.session_state.organization_audit

            if audit is not None:

                with st.expander("View Dataset B organization audit"):
                    st.dataframe(
                        audit,
                        use_container_width=True,
                        hide_index=True
                    )

        else:

            st.info(
                "Dataset B has not been generated yet. "
                "Go to Data Ordering & Organization to create it. "
                "Dataset A is already available and remains usable."
            )

        # ------------------------------
        # ORIGINAL DATA PROTECTION
        # ------------------------------

        st.divider()

        st.subheader("Original Dataset Protection")

        st.success(
            "The original uploaded dataset, Dataset A and Dataset B are "
            "stored separately. Organizing Dataset B does not overwrite "
            "Dataset A or the original upload."
        )

        st.subheader("Next: Machine Learning Workspace")

        st.write(
            "Go to Machine Learning and select Dataset A or Dataset B. "
            "All ML stages will use the selected cleaned dataset."
        )


# ==================================================
# ML READINESS & DATA LEAKAGE DETECTION
# ==================================================

elif menu == "ML Readiness & Leakage Detection":

    st.header("ML Readiness & Data Leakage Detection Agent")

    st.write(
        "Evaluate the selected cleaned dataset for machine-learning suitability "
        "and identify possible data-quality and target-leakage concerns."
    )

    df = get_ml_dataset()

    if df is not None:

        st.subheader("Step 1: Select Target Column")

        target_options = ["Not selected"] + list(df.columns)

        selected_target = st.selectbox(
            "Target column",
            options=target_options,
            index=0,
            key="readiness_target_selector"
        )

        target_column = (
            None if selected_target == "Not selected"
            else selected_target
        )

        st.divider()

        if st.button(
            "Run ML Readiness Analysis",
            type="primary"
        ):

            try:

                report, summary = analyze_ml_readiness(
                    df,
                    target_column
                )

                st.session_state.ml_readiness_report = report
                st.session_state.ml_readiness_summary = summary
                st.session_state.ml_target_column = selected_target

            except Exception as e:
                st.error(f"ML readiness analysis failed: {e}")

        report = st.session_state.ml_readiness_report

        if report is not None:

            if st.session_state.ml_target_column != selected_target:

                st.info(
                    "The target selection changed. Run the analysis again."
                )

            else:

                summary = st.session_state.ml_readiness_summary

                st.subheader("Dataset ML Overview")

                c1, c2, c3, c4 = st.columns(4)

                c1.metric("Rows", summary["rows"])
                c2.metric("Columns", summary["columns"])
                c3.metric("Numeric Features", summary["numeric_columns"])
                c4.metric(
                    "Categorical Features",
                    summary["categorical_columns"]
                )

                c5, c6, c7 = st.columns(3)

                c5.metric("Missing Cells", summary["missing_cells"])
                c6.metric("Duplicate Rows", summary["duplicate_rows"])
                c7.metric("Infinite Values", summary["infinite_values"])

                st.divider()

                st.subheader("Detailed ML Readiness Report")

                st.dataframe(
                    report,
                    use_container_width=True,
                    hide_index=True
                )

                counts = report["Status"].value_counts()

                r1, r2, r3 = st.columns(3)

                r1.metric("Passed", int(counts.get("Passed", 0)))
                r2.metric("Warnings", int(counts.get("Warning", 0)))
                r3.metric(
                    "Not Checked / Review",
                    int(
                        counts.get("Not Checked", 0)
                        + counts.get("Needs Review", 0)
                    )
                )

                st.subheader("Agent Recommendations")

                for _, result in report.iterrows():

                    with st.expander(str(result["Area"])):

                        st.write("**Finding:** " + str(result["Finding"]))
                        st.write("**Status:** " + str(result["Status"]))
                        st.write(
                            "**Recommendation:** "
                            + str(result["Recommendation"])
                        )

                st.warning(
                    "This is an initial readiness assessment, not a guarantee "
                    "of model performance. Verify possible leakage using "
                    "domain knowledge and feature availability."
                )

                st.download_button(
                    "Download ML Readiness Report",
                    data=dataframe_csv_bytes(report),
                    file_name="cleanflow_ml_readiness_report.csv",
                    mime="text/csv"
                )

        else:

            st.info(
                "Select a target column if available, then run ML readiness analysis."
            )


# ==================================================
# SMART FEATURE ANALYSIS
# ==================================================

elif menu == "Smart Feature Analysis":

    st.header("Smart Feature Analysis Agent")

    st.write(
        "Analyze features to identify possible data-quality problems, "
        "identifier columns and potential target leakage."
    )

    df = get_ml_dataset()

    if df is not None:

        selected_target = st.selectbox(
            "Choose target column",
            options=["Not selected"] + list(df.columns),
            key="feature_target_selector"
        )

        if selected_target == "Not selected":

            st.info("Select a target column before running feature analysis.")

        else:

            if st.button(
                "Run Smart Feature Analysis",
                type="primary"
            ):

                try:

                    report, summary = analyze_features(
                        df,
                        selected_target
                    )

                    st.session_state.feature_analysis_report = report
                    st.session_state.feature_analysis_summary = summary
                    st.session_state.feature_analysis_target = selected_target

                except Exception as e:
                    st.error(f"Feature analysis failed: {e}")

            report = st.session_state.feature_analysis_report

            if report is not None:

                if (
                    st.session_state.feature_analysis_target
                    != selected_target
                ):

                    st.info(
                        "Your target selection changed. Run feature analysis again."
                    )

                else:

                    summary = st.session_state.feature_analysis_summary

                    st.divider()

                    st.subheader("Feature Analysis Overview")

                    c1, c2, c3 = st.columns(3)

                    c1.metric("Total Features", summary["total_features"])
                    c2.metric("High Risk", summary["high_risk"])
                    c3.metric("Medium Risk", summary["medium_risk"])

                    c4, c5, c6 = st.columns(3)

                    c4.metric(
                        "Needs Preprocessing",
                        summary["needs_preprocessing"]
                    )

                    c5.metric(
                        "No Obvious Issue",
                        summary["no_obvious_issue"]
                    )

                    c6.metric("Target Column", selected_target)

                    st.divider()

                    st.subheader("Detailed Feature Analysis")

                    st.dataframe(
                        report,
                        use_container_width=True,
                        hide_index=True
                    )

                    st.subheader("Individual Feature Explanations")

                    for _, feature in report.iterrows():

                        with st.expander(
                            f"{feature['Feature']} - {feature['Feature Status']}"
                        ):

                            for field in [
                                "Data Type",
                                "Unique Values",
                                "Missing Values",
                                "Unique Ratio",
                                "Target Association",
                                "Feature Status",
                                "Risk Explanation",
                                "Recommendation"
                            ]:

                                if field in feature.index:
                                    st.write(
                                        f"**{field}:** {feature[field]}"
                                    )

                    st.warning(
                        "Feature association and correlation do not prove "
                        "data leakage or predictive usefulness."
                    )

                    st.download_button(
                        "Download Feature Analysis Report",
                        data=dataframe_csv_bytes(report),
                        file_name="cleanflow_feature_analysis_report.csv",
                        mime="text/csv"
                    )

            else:

                st.info(
                    "Select a target column and run Smart Feature Analysis."
                )


# ==================================================
# AUTOMATED ML PREPROCESSING
# ==================================================

elif menu == "Automated ML Preprocessing":

    st.header("Automated ML Preprocessing Agent")

    st.write(
        "Prepare numerical and categorical features for machine learning "
        "using reusable preprocessing pipelines."
    )

    df = get_ml_dataset()

    if df is not None:

        selected_target = st.selectbox(
            "Choose the column to predict",
            options=list(df.columns),
            key="preprocessing_target_selector"
        )

        test_percentage = st.slider(
            "Testing data percentage",
            min_value=10,
            max_value=40,
            value=20,
            step=5
        )

        test_size = test_percentage / 100

        st.write(
            f"Training data: {100 - test_percentage}% | "
            f"Testing data: {test_percentage}%"
        )

        st.info(
            "Missing target values are excluded. Missing feature values "
            "are imputed using training data only."
        )

        if st.button(
            "Run ML Preprocessing",
            type="primary"
        ):

            try:

                results = prepare_ml_data(
                    df,
                    selected_target,
                    test_size=test_size
                )

                st.session_state.preprocessing_results = results
                st.session_state.preprocessing_target = selected_target
                st.session_state.preprocessing_test_size = test_percentage

                # Clear downstream results after new preprocessing.
                st.session_state.model_training_results = None
                st.session_state.model_training_target = None
                st.session_state.model_training_task = None
                st.session_state.explainability_results = None
                st.session_state.explainability_model_name = None
                st.session_state.model_package_results = None

                st.success("ML preprocessing completed successfully.")

            except Exception as e:

                st.session_state.preprocessing_results = None

                st.error(f"ML preprocessing failed: {e}")

        results = st.session_state.preprocessing_results

        if results is not None:

            if (
                st.session_state.preprocessing_target != selected_target
                or st.session_state.preprocessing_test_size != test_percentage
            ):

                st.info(
                    "Your target or split percentage changed. "
                    "Run preprocessing again."
                )

            else:

                summary = results["summary"]

                st.divider()

                st.subheader("Preprocessing Summary")

                c1, c2, c3, c4 = st.columns(4)

                c1.metric("Original Rows", summary["original_rows"])
                c2.metric("Usable Rows", summary["processed_rows"])
                c3.metric("Training Rows", summary["training_rows"])
                c4.metric("Testing Rows", summary["testing_rows"])

                c5, c6, c7 = st.columns(3)

                c5.metric("Numeric Features", summary["numeric_features"])
                c6.metric(
                    "Categorical Features",
                    summary["categorical_features"]
                )
                c7.metric(
                    "Generated ML Features",
                    summary["generated_features"]
                )

                st.write(f"**Target column:** {summary['target_column']}")
                st.write(f"**Detected target type:** {summary['target_type']}")
                st.write(
                    "**Rows removed due to missing target:** "
                    f"{summary['removed_target_rows']}"
                )
                st.write(
                    "**Excluded features:** "
                    f"{summary['excluded_features']}"
                )

                if summary["excluded_features"] > 0:
                    st.warning(
                        "Some columns were excluded because they contain "
                        "only missing values or unsupported data types."
                    )

                st.subheader("Preprocessing Operations Report")

                st.dataframe(
                    results["report"],
                    use_container_width=True,
                    hide_index=True
                )

                train_features = pd.DataFrame(
                    get_dense_array(results["X_train_processed"]),
                    columns=results["feature_names"],
                    index=results["X_train"].index
                )

                train_target = pd.Series(
                    results["y_train"],
                    index=train_features.index
                )

                train_df = train_features.copy()
                train_df[summary["target_column"]] = train_target.values

                st.subheader("Processed Training Data")

                st.dataframe(
                    train_df.head(20),
                    use_container_width=True
                )

                st.caption(
                    f"Training dataset contains {len(train_df)} rows."
                )

                test_features = pd.DataFrame(
                    get_dense_array(results["X_test_processed"]),
                    columns=results["feature_names"],
                    index=results["X_test"].index
                )

                test_target = pd.Series(
                    results["y_test"],
                    index=test_features.index
                )

                test_df = test_features.copy()
                test_df[summary["target_column"]] = test_target.values

                st.subheader("Processed Testing Data")

                st.dataframe(
                    test_df.head(20),
                    use_container_width=True
                )

                st.caption(
                    f"Testing dataset contains {len(test_df)} rows."
                )

                st.subheader("Download ML-Ready Datasets")

                c1, c2 = st.columns(2)

                with c1:
                    st.download_button(
                        "Download Training Dataset",
                        data=dataframe_csv_bytes(train_df),
                        file_name="cleanflow_training_data.csv",
                        mime="text/csv",
                        use_container_width=True
                    )

                with c2:
                    st.download_button(
                        "Download Testing Dataset",
                        data=dataframe_csv_bytes(test_df),
                        file_name="cleanflow_testing_data.csv",
                        mime="text/csv",
                        use_container_width=True
                    )

                st.download_button(
                    "Download Preprocessing Report",
                    data=dataframe_csv_bytes(results["report"]),
                    file_name="cleanflow_preprocessing_report.csv",
                    mime="text/csv"
                )

                pipeline_buffer = io.BytesIO()

                pickle.dump(
                    results["preprocessor"],
                    pipeline_buffer
                )

                pipeline_buffer.seek(0)

                st.subheader("Reusable Preprocessing Pipeline")

                st.download_button(
                    "Download Preprocessing Pipeline (.pkl)",
                    data=pipeline_buffer.getvalue(),
                    file_name="cleanflow_preprocessing_pipeline.pkl",
                    mime="application/octet-stream"
                )

                st.warning(
                    "The preprocessing pipeline contains transformations, "
                    "not a trained prediction model. Load pickle files only "
                    "from trusted sources."
                )

                st.info(
                    "The preprocessing pipeline was fitted on training data "
                    "and applied to testing data. The original upload was not modified."
                )


# ==================================================
# AUTOMATED MODEL TRAINING & EVALUATION
# ==================================================

elif menu == "Automated Model Training":

    st.header("Automated Model Training & Evaluation Agent")

    st.write(
        "Train multiple machine-learning algorithms, compare performance "
        "and identify the best-performing candidate model."
    )

    preprocessing_results = st.session_state.preprocessing_results

    if preprocessing_results is None:

        st.warning("ML preprocessing has not been completed yet.")

        st.info(
            "Go to Automated ML Preprocessing, select a target column "
            "and run preprocessing first."
        )

    else:

        preprocessing_summary = preprocessing_results["summary"]

        st.subheader("Prepared Dataset")

        c1, c2, c3, c4 = st.columns(4)

        c1.metric(
            "Training Rows",
            preprocessing_summary["training_rows"]
        )

        c2.metric(
            "Testing Rows",
            preprocessing_summary["testing_rows"]
        )

        c3.metric(
            "Prepared Features",
            preprocessing_summary["generated_features"]
        )

        c4.metric(
            "Target Column",
            preprocessing_summary["target_column"]
        )

        task_type = st.selectbox(
            "Select prediction task",
            ["Classification", "Regression"],
            key="model_task_selector"
        )

        st.caption(
            "Choose Classification for category prediction and Regression "
            "for numerical value prediction."
        )

        if (
            preprocessing_summary["processed_rows"] < 5
            or preprocessing_summary["training_rows"] < 2
            or preprocessing_summary["testing_rows"] < 1
        ):

            st.warning(
                "The dataset is too small for a useful model evaluation."
            )

        else:

            if st.button(
                "Train and Evaluate Models",
                type="primary"
            ):

                st.session_state.explainability_results = None
                st.session_state.explainability_model_name = None
                st.session_state.model_package_results = None

                try:

                    X_train_processed = pd.DataFrame(
                        get_dense_array(
                            preprocessing_results["X_train_processed"]
                        ),
                        columns=preprocessing_results["feature_names"]
                    )

                    X_test_processed = pd.DataFrame(
                        get_dense_array(
                            preprocessing_results["X_test_processed"]
                        ),
                        columns=preprocessing_results["feature_names"]
                    )

                    y_train = pd.Series(
                        preprocessing_results["y_train"]
                    ).reset_index(drop=True)

                    y_test = pd.Series(
                        preprocessing_results["y_test"]
                    ).reset_index(drop=True)

                    with st.spinner(
                        "Training and evaluating machine-learning models..."
                    ):

                        model_results = train_and_evaluate_models(
                            X_train=X_train_processed,
                            X_test=X_test_processed,
                            y_train=y_train,
                            y_test=y_test,
                            task_type=task_type
                        )

                    st.session_state.model_training_results = model_results

                    st.session_state.model_training_target = (
                        preprocessing_summary["target_column"]
                    )

                    st.session_state.model_training_task = task_type

                    st.success(
                        "Model training and evaluation completed."
                    )

                except Exception as e:

                    st.session_state.model_training_results = None

                    st.error(f"Model training failed: {e}")

            model_results = st.session_state.model_training_results

            if model_results is not None:

                if (
                    st.session_state.model_training_target
                    != preprocessing_summary["target_column"]
                    or st.session_state.model_training_task != task_type
                ):

                    st.info(
                        "The target or task type changed. Train the models again."
                    )

                else:

                    summary = model_results["summary"]
                    comparison = model_results["results"]

                    st.divider()

                    st.subheader("Model Training Summary")

                    c1, c2, c3 = st.columns(3)

                    c1.metric(
                        "Models Attempted",
                        summary["Models Attempted"]
                    )

                    c2.metric(
                        "Successfully Trained",
                        summary["Models Trained Successfully"]
                    )

                    c3.metric(
                        "Models Failed",
                        summary["Models Failed"]
                    )

                    st.subheader("Best Model Selection")

                    st.success(
                        f"Best Model: {summary['Best Model']}"
                    )

                    c1, c2, c3 = st.columns(3)

                    c1.metric(
                        "Prediction Task",
                        summary["Task Type"]
                    )

                    c2.metric(
                        "Best Evaluation Metric",
                        summary["Best Metric"]
                    )

                    c3.metric(
                        "Best Score",
                        summary["Best Score"]
                    )

                    st.dataframe(
                        comparison,
                        use_container_width=True,
                        hide_index=True
                    )

                    if summary["Task Type"] == "Classification":

                        metric_columns = [
                            "Accuracy",
                            "Precision",
                            "Recall",
                            "F1 Score"
                        ]

                        selected_metric = st.selectbox(
                            "Choose classification metric",
                            metric_columns
                        )

                        chart_data = comparison.set_index("Model")[
                            selected_metric
                        ]

                        fig, ax = plt.subplots(figsize=(10, 5))

                        chart_data.plot(kind="bar", ax=ax)

                        ax.set_title(
                            f"Model Comparison - {selected_metric}"
                        )

                        ax.set_ylabel(selected_metric)
                        ax.set_xlabel("Model")
                        ax.set_ylim(0, 1.05)
                        ax.tick_params(axis="x", rotation=30)

                        st.pyplot(fig)
                        plt.close(fig)

                    else:

                        metric_columns = [
                            "MAE",
                            "MSE",
                            "RMSE",
                            "R2 Score"
                        ]

                        selected_metric = st.selectbox(
                            "Choose regression metric",
                            metric_columns
                        )

                        chart_data = comparison.set_index("Model")[
                            selected_metric
                        ]

                        fig, ax = plt.subplots(figsize=(10, 5))

                        chart_data.plot(kind="bar", ax=ax)

                        ax.set_title(
                            f"Model Comparison - {selected_metric}"
                        )

                        ax.set_ylabel(selected_metric)
                        ax.set_xlabel("Model")
                        ax.tick_params(axis="x", rotation=30)

                        st.pyplot(fig)
                        plt.close(fig)

                    st.subheader("Best Model Prediction Comparison")

                    prediction_df = model_results["predictions"]

                    st.dataframe(
                        prediction_df,
                        use_container_width=True,
                        hide_index=True
                    )

                    st.download_button(
                        "Download Prediction Comparison",
                        data=dataframe_csv_bytes(prediction_df),
                        file_name="cleanflow_model_predictions.csv",
                        mime="text/csv"
                    )

                    st.download_button(
                        "Download Model Comparison Report",
                        data=dataframe_csv_bytes(comparison),
                        file_name="cleanflow_model_comparison.csv",
                        mime="text/csv"
                    )

                    model_buffer = io.BytesIO()

                    pickle.dump(
                        model_results["best_model"],
                        model_buffer
                    )

                    model_buffer.seek(0)

                    st.download_button(
                        "Download Best Model (.pkl)",
                        data=model_buffer.getvalue(),
                        file_name="cleanflow_best_model.pkl",
                        mime="application/octet-stream"
                    )

                    if model_results["errors"]:

                        st.subheader("Models That Could Not Be Trained")

                        for model_name, error in model_results["errors"].items():

                            with st.expander(model_name):
                                st.error(error)

                    st.warning(
                        "The best model is only the best among the tested "
                        "candidates. Small datasets can produce unstable "
                        "evaluation scores."
                    )

                    st.info(
                        "For production use, evaluate with a larger "
                        "representative dataset and suitable cross-validation."
                    )


# ==================================================
# AUTOMATED MODEL EXPLAINABILITY
# ==================================================

elif menu == "Automated Model Explainability":

    st.header("Automated Model Explainability Agent")

    st.write(
        "Understand which prepared features influence the selected "
        "machine-learning model."
    )

    preprocessing_results = st.session_state.preprocessing_results
    model_results = st.session_state.model_training_results

    if preprocessing_results is None:

        st.warning("Complete Automated ML Preprocessing first.")

    elif model_results is None:

        st.warning("Train and evaluate machine-learning models first.")

    else:

        model_name = model_results.get(
            "best_model_name",
            model_results["summary"].get("Best Model", "Best Model")
        )

        st.success(f"Best candidate model: {model_name}")

        st.write(
            f"**Prediction task:** "
            f"{st.session_state.model_training_task or 'Not available'}"
        )

        st.write(
            f"**Target column:** "
            f"{preprocessing_results['summary']['target_column']}"
        )

        st.info(
            "Feature importance does not prove that a feature causes a prediction."
        )

        if st.button(
            "Generate Model Explainability Report",
            type="primary"
        ):

            try:

                X_train_explain = pd.DataFrame(
                    get_dense_array(
                        preprocessing_results["X_train_processed"]
                    ),
                    columns=preprocessing_results["feature_names"]
                )

                X_test_explain = pd.DataFrame(
                    get_dense_array(
                        preprocessing_results["X_test_processed"]
                    ),
                    columns=preprocessing_results["feature_names"]
                )

                y_train_explain = pd.Series(
                    preprocessing_results["y_train"]
                ).reset_index(drop=True)

                y_test_explain = pd.Series(
                    preprocessing_results["y_test"]
                ).reset_index(drop=True)

                with st.spinner("Analyzing model feature influence..."):

                    explanation = explain_model(
                        model=model_results["best_model"],
                        X_train=X_train_explain,
                        y_train=y_train_explain,
                        feature_names=preprocessing_results["feature_names"],
                        X_test=X_test_explain,
                        y_test=y_test_explain
                    )

                st.session_state.explainability_results = explanation
                st.session_state.explainability_model_name = model_name

                st.success("Model explainability analysis completed.")

            except Exception as e:

                st.session_state.explainability_results = None

                st.error(
                    f"Model explainability analysis failed: {e}"
                )

        explanation = st.session_state.explainability_results

        if explanation is not None:

            if (
                st.session_state.explainability_model_name
                != model_name
            ):

                st.info(
                    "The selected model changed. Generate the report again."
                )

            else:

                summary = explanation["summary"]
                importance_df = explanation["importance"]
                permutation_df = explanation["permutation_importance"]

                st.divider()

                st.subheader("Explainability Summary")

                c1, c2, c3, c4 = st.columns(4)

                c1.metric("Total Features", summary["total_features"])
                c2.metric(
                    "Features with Importance",
                    summary["explained_features"]
                )
                c3.metric(
                    "Top Influential Feature",
                    summary["top_feature"]
                )
                c4.metric("Reliability", summary["reliability"])

                st.write(
                    f"**Explanation method:** "
                    f"{summary['explanation_method']}"
                )

                st.dataframe(
                    importance_df,
                    use_container_width=True,
                    hide_index=True
                )

                if not importance_df.empty:

                    chart_data = (
                        importance_df.head(10)
                        .sort_values("Importance Percentage")
                        .set_index("Feature")["Importance Percentage"]
                    )

                    fig, ax = plt.subplots(figsize=(10, 5))

                    chart_data.plot(kind="barh", ax=ax)

                    ax.set_title("Top Feature Importance")
                    ax.set_xlabel("Relative Importance (%)")
                    ax.set_ylabel("Prepared Feature")

                    st.pyplot(fig)
                    plt.close(fig)

                st.download_button(
                    "Download Feature Importance Report",
                    data=dataframe_csv_bytes(importance_df),
                    file_name="cleanflow_feature_importance.csv",
                    mime="text/csv"
                )

                st.subheader("Permutation Importance")

                if not permutation_df.empty:

                    st.dataframe(
                        permutation_df,
                        use_container_width=True,
                        hide_index=True
                    )

                    st.download_button(
                        "Download Permutation Importance Report",
                        data=dataframe_csv_bytes(permutation_df),
                        file_name="cleanflow_permutation_importance.csv",
                        mime="text/csv"
                    )

                else:

                    st.warning(explanation["evaluation_note"])

                if explanation["warnings"]:

                    st.subheader("Reliability Warnings")

                    for warning in explanation["warnings"]:
                        st.warning(warning)

                st.info(explanation["evaluation_note"])

                st.warning(
                    "Feature importance is model-dependent and can be "
                    "affected by correlated features and sample size."
                )


# ==================================================
# MODEL PACKAGING & PREDICTION
# ==================================================

elif menu == "Model Packaging & Prediction":

    st.header("Reproducible ML Pipeline & Model Packaging Agent")

    st.write(
        "Package the trained model together with its fitted preprocessing "
        "pipeline and generate predictions on new datasets."
    )

    preprocessing_results = st.session_state.preprocessing_results
    model_results = st.session_state.model_training_results

    if preprocessing_results is None:

        st.warning("Complete Automated ML Preprocessing first.")

    elif model_results is None:

        st.warning("Complete Automated Model Training first.")

    else:

        preprocessing_summary = preprocessing_results["summary"]

        model_name = model_results.get(
            "best_model_name",
            model_results["summary"].get("Best Model", "Best Model")
        )

        st.subheader("Selected Model")

        c1, c2, c3 = st.columns(3)

        c1.metric("Selected Model", model_name)
        c2.metric(
            "Target Column",
            preprocessing_summary["target_column"]
        )
        c3.metric(
            "Prediction Task",
            st.session_state.model_training_task or "Not available"
        )

        st.info(
            "The package includes the fitted preprocessing pipeline and "
            "the selected trained model."
        )

        if st.button(
            "Create Reusable Model Package",
            type="primary"
        ):

            try:

                with st.spinner(
                    "Packaging model and preprocessing pipeline..."
                ):

                    package_result = package_trained_model(
                        model=model_results["best_model"],
                        preprocessor=preprocessing_results["preprocessor"],
                        feature_names=preprocessing_results["feature_names"],
                        target_column=preprocessing_summary["target_column"],
                        model_name=model_name,
                        task_type=(
                            st.session_state.model_training_task or "Unknown"
                        )
                    )

                if package_result["success"]:

                    st.session_state.model_package_results = package_result

                    st.success(package_result["message"])

                else:

                    st.session_state.model_package_results = None

                    st.error(package_result["message"])

            except Exception as e:

                st.session_state.model_package_results = None

                st.error(f"Model packaging failed: {e}")

        package_result = st.session_state.model_package_results

        if package_result and package_result.get("success"):

            package = package_result["package"]

            st.divider()

            st.subheader("Download Model Package")

            st.write(f"**Model:** {package['model_name']}")
            st.write(f"**Target:** {package['target_column']}")
            st.write(f"**Task:** {package['task_type']}")
            st.write(
                f"**Prepared features:** {len(package['feature_names'])}"
            )
            st.write(f"**Created at:** {package['created_at']}")

            package_bytes = pickle.dumps(package)

            st.download_button(
                "Download Reusable Model Package (.pkl)",
                data=package_bytes,
                file_name="cleanflow_model_package.pkl",
                mime="application/octet-stream"
            )

            st.warning(
                "Only load pickle files from trusted sources. "
                "A pickle file can execute code when loaded."
            )

            st.divider()

            st.subheader("Test Predictions on New Data")

            st.write(
                "Upload a CSV containing the original input feature columns."
            )

            prediction_file = st.file_uploader(
                "Upload new dataset (CSV)",
                type=["csv"],
                key="packaged_model_prediction_upload"
            )

            if prediction_file is not None:

                try:

                    new_data = pd.read_csv(prediction_file)

                    st.dataframe(
                        new_data.head(10),
                        use_container_width=True,
                        hide_index=True
                    )

                    if st.button(
                        "Generate Predictions",
                        type="primary"
                    ):

                        prediction_result = predict_with_package(
                            package=package,
                            new_data=new_data
                        )

                        if prediction_result["success"]:

                            predictions_df = prediction_result["predictions"]

                            st.success(prediction_result["message"])

                            st.subheader("Prediction Results")

                            st.dataframe(
                                predictions_df,
                                use_container_width=True,
                                hide_index=True
                            )

                            st.download_button(
                                "Download Predictions CSV",
                                data=dataframe_csv_bytes(predictions_df),
                                file_name="cleanflow_predictions.csv",
                                mime="text/csv"
                            )

                        else:

                            st.error(prediction_result["message"])

                except Exception as e:

                    st.error(
                        f"Could not read or process the uploaded CSV: {e}"
                    )

        else:

            st.info(
                "Create a model package to enable downloading and testing "
                "predictions on new data."
            )


# ==================================================
# SIDEBAR FOOTER
# ==================================================

st.sidebar.divider()

st.sidebar.caption(
    "CleanFlow AI | Data Cleaning + ML Workspaces"
)
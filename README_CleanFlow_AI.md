# CleanFlow AI – Autonomous Data Cleaning Platform

An intelligent, autonomous data cleaning platform that analyzes datasets, identifies data quality issues, applies evidence-based corrections, and prepares reliable datasets for Machine Learning.

## 🚀 Project Overview

Real-world datasets often contain missing values, duplicate records, inconsistent formatting, outliers, and other data quality problems.

Traditional data cleaning requires significant manual effort. CleanFlow AI aims to simplify this process through autonomous data quality analysis, intelligent repair strategies, validation, and ML-ready data preparation.

## 🎯 Key Features

### 1. Automated Data Profiling
- Upload CSV and Excel datasets.
- Analyze dataset structure and data types.
- Generate data quality summaries.

### 2. Data Quality Analysis
- Detect missing values.
- Identify duplicate records.
- Detect outliers and inconsistent values.
- Identify potential data quality issues.

### 3. Autonomous Data Repair & Exception Intelligence
- Apply evidence-based cleaning strategies.
- Automatically repair safe and justified issues.
- Identify high-risk and unresolved exceptions.
- Preserve uncertain original values.
- Document unresolved issues without blocking dataset generation.

### 4. Data Ordering & Organization
- Organize complete rows using selected columns.
- Maintain relationships between rows and columns.
- Rearrange column display order safely.
- Preserve the integrity of dataset records.

### 5. Data Validation
- Validate the cleaned dataset.
- Compare data quality before and after cleaning.
- Identify remaining data quality issues.

### 6. Machine Learning Workflow
- Use the final cleaned dataset as input.
- Support cleaned dataset selection from the repair and organization workflows.
- Analyze ML readiness and potential data leakage.
- Perform feature analysis and preprocessing.
- Train and evaluate machine learning models.
- Generate model explanations and package trained models.

## 🛠️ Technologies Used

- Python
- Streamlit
- Pandas
- NumPy
- Scikit-learn
- Machine Learning
- Data Visualization

## ⚙️ Installation and Setup

### Step 1: Clone the repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

### Step 2: Navigate to the project folder

```bash
cd CleanFlow-AI
```

### Step 3: Create a virtual environment

```bash
python -m venv .venv
```

### Step 4: Activate the environment (Windows)

```bash
.venv\Scripts\activate
```

### Step 5: Install dependencies

```bash
pip install -r requirements.txt
```

### Step 6: Run the application

```bash
streamlit run main.py
```

## 💡 Project Workflow

1. Upload the original dataset.
2. Analyze dataset quality.
3. Perform autonomous data repair.
4. Identify and document unresolved exceptions.
5. Organize the cleaned dataset when required.
6. Validate the final cleaned dataset.
7. Select a cleaned dataset for Machine Learning.
8. Perform preprocessing, training, evaluation, and model packaging.

## 🔒 Data Integrity

- Original uploaded datasets remain unchanged.
- Row and column relationships are preserved.
- Uncertain values are not blindly modified.
- Unresolved exceptions are documented.
- Machine Learning uses cleaned dataset outputs rather than the original uploaded dataset.

## 🎯 Project Objective

To reduce manual data preparation effort and provide a reliable, transparent, and reproducible data cleaning workflow that supports downstream Machine Learning applications.

## 👩‍💻 Author

**Gayatri**

## ⭐ Project

CleanFlow AI – Autonomous Data Cleaning Platform

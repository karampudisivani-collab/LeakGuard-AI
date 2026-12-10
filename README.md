# LeakGuard AI
### Intelligent Financial Transaction Analysis & Leakage Detection System

LeakGuard AI is an intelligent financial data analysis and anomaly detection platform designed to identify potential financial irregularities, suspicious transaction patterns, and possible financial leakages. It combines statistical analysis, machine learning algorithms, and predefined business rules to automate transaction examination and support structured financial investigations.

The application provides a unified dashboard where users can upload financial datasets, assess data quality, analyze transactions, visualize risk patterns, and investigate flagged records through an interactive interface.

---

## Table of Contents

1. [Project Overview](#project-overview)
2. [Key Features](#key-features)
3. [Detection Methodologies](#detection-methodologies)
4. [How LeakGuard AI Works](#how-leakguard-ai-works)
5. [Technology Stack](#technology-stack)
6. [System Architecture](#system-architecture)
7. [Dashboard Modules](#dashboard-modules)
8. [Supported File Formats](#supported-file-formats)
9. [Installation and Setup](#installation-and-setup)
10. [Running the Application](#running-the-application)
11. [Project Structure](#project-structure)
12. [Risk Assessment](#risk-assessment)
13. [Investigation Workflow](#investigation-workflow)
14. [Future Enhancements](#future-enhancements)
15. [Limitations](#limitations)
16. [Contributing](#contributing)

---

## Project Overview

Financial leakage can occur through duplicate transactions, incorrect pricing, unusual payment patterns, vendor discrepancies, inventory mismatches, and other operational irregularities.

Traditional financial examination often requires manually reviewing large volumes of transaction records, making the process time-consuming and difficult to scale.

LeakGuard AI addresses this challenge by providing an automated financial analysis pipeline that:

- Processes uploaded financial datasets.
- Identifies missing values, duplicate records, and inconsistent data.
- Applies statistical and machine learning techniques to detect anomalies.
- Uses business rules to identify predefined financial irregularities.
- Assigns risk scores to transactions.
- Examines vendor and inventory-related patterns.
- Provides visual insights through an interactive dashboard.
- Supports investigation tracking and feedback.

The system is designed as a decision-support platform. Its findings highlight transactions that may require attention, while final verification remains with human investigators.

---

## Key Features

### 1. Unified Data Upload

- Upload a single financial dataset through one upload interface.
- Supports multiple file formats.
- Extracts available transaction data for analysis.
- Designed to accommodate datasets of different sizes within application resource limits.

### 2. Data Preprocessing and Normalization

- Standardizes column names.
- Identifies missing values.
- Detects duplicate records.
- Highlights inconsistent entries.
- Provides a preview of proposed data transformations.
- Allows users to review and approve normalization before analysis.

### 3. Data Quality Assessment

Evaluates uploaded datasets based on:

- Missing values.
- Duplicate transactions.
- Inconsistent records.
- Invalid or incomplete entries.
- Data completeness and reliability.

### 4. Hybrid Anomaly Detection

Combines multiple detection approaches:

- Business Rule Detection
- Interquartile Range (IQR)
- Isolation Forest
- Random Forest

Combining different techniques helps identify irregularities that may not be detected by a single method.

### 5. Transaction Risk Scoring

- Assigns risk scores to analyzed transactions.
- Highlights potentially suspicious records.
- Categorizes transactions according to their risk levels.
- Helps prioritize records for further investigation.

### 6. Vendor Intelligence

Examines vendor-related transaction patterns to identify:

- Unusual pricing variations.
- Repeated vendor discrepancies.
- Suspicious transaction patterns.
- Potential supplier-related irregularities.

### 7. Inventory Analysis

Examines inventory and product-related information to identify:

- Pricing inconsistencies.
- Inventory discrepancies.
- Unusual product quantities.
- Potential irregularities in purchasing patterns.

### 8. AI-Powered Insights

Provides analytical observations based on detected transaction patterns, risk indicators, and dataset characteristics.

The insight functionality helps users interpret analysis results and understand which areas may require additional examination.

### 9. Interactive Dashboard

The dashboard provides:

- Dataset summaries.
- Key performance indicators (KPIs).
- Risk distributions.
- Detection method comparisons.
- Interactive charts and graphs.
- Flagged transaction tables.
- Investigation details.
- Analytical summaries.

### 10. Investigation and Feedback

- Review flagged transactions.
- Record investigation outcomes.
- Classify findings as confirmed leakage, legitimate transactions, or requiring further investigation.
- Maintain investigation history.
- Store feedback using SQLite.
- Support the use of verified outcomes for future model improvements.

---

## Detection Methodologies

LeakGuard AI combines statistical methods, machine learning algorithms, and deterministic business rules.

| Method | Purpose |
|---|---|
| Business Rules | Identifies predefined financial irregularities and transaction inconsistencies. |
| IQR | Detects unusual numerical values using statistical boundaries. |
| Isolation Forest | Identifies anomalies based on how easily observations can be isolated. |
| Random Forest | Provides an additional classification-based assessment of suspicious transaction patterns. |

### 1. Business Rule Detection

Uses predefined conditions to identify irregularities such as:

- Duplicate transaction identifiers.
- Duplicate transaction fingerprints.
- Unusual transaction amounts.
- Amount mismatches.
- Abnormally high product prices.
- Other rule-defined inconsistencies.

### 2. Interquartile Range (IQR)

The IQR method identifies statistical outliers using the first quartile (Q1) and third quartile (Q3).

\[
IQR = Q3-Q1
\]

The lower and upper boundaries are calculated as:

\[
Lower = Q1-1.5(IQR)
\]

\[
Upper = Q3+1.5(IQR)
\]

Values outside these boundaries are identified as potential statistical anomalies.

### 3. Isolation Forest

Isolation Forest is an unsupervised machine learning algorithm used for anomaly detection.

It identifies unusual observations by isolating data points through randomly selected features and split values. Anomalies generally require fewer splits to isolate than normal observations.

### 4. Random Forest

Random Forest is an ensemble machine learning algorithm that combines multiple decision trees to produce classification results.

In LeakGuard AI, it provides an additional assessment of transaction patterns using the available detection signals and training labels generated by the analysis workflow.

Its predictions are treated as review indicators rather than confirmed financial leakage findings.

---

## How LeakGuard AI Works

The application follows a structured processing pipeline.

1. **Dataset Upload:** The user uploads a financial dataset through the dashboard.

2. **Data Extraction:** The system extracts available transaction information from the uploaded file.

3. **Preprocessing:** Column names and data structures are standardized.

4. **Data Quality Assessment:** Missing values, duplicates, and inconsistencies are identified.

5. **Normalization:** Proposed transformations are presented for review and approval.

6. **Anomaly Detection:** Business rules, IQR, Isolation Forest, and Random Forest examine transaction patterns.

7. **Risk Assessment:** Detection results contribute to transaction risk scores.

8. **Visualization:** The dashboard displays KPIs, charts, risk distributions, and flagged transactions.

9. **Investigation:** Users examine suspicious records and document their findings.

10. **Feedback Storage:** Investigation outcomes are maintained for future reference and potential model improvements.

---

## Technology Stack

| Technology | Purpose |
|---|---|
| Python | Primary programming language |
| Streamlit | Interactive web application framework |
| Pandas | Data processing and manipulation |
| NumPy | Numerical computations |
| Scikit-learn | Machine learning and anomaly detection |
| Plotly | Interactive data visualization |
| SQLite | Investigation and feedback storage |
| openpyxl | Excel file processing |
| pypdf | PDF text extraction |

---

## System Architecture

The application is organized into interconnected processing modules.

```text
             USER
               |
               v
       STREAMLIT DASHBOARD
               |
               v
        DATA INGESTION
               |
               v
        FILE PROCESSING
               |
               v
     DATA PREPROCESSING
               |
               v
     DATA QUALITY CHECKS
               |
               v
       NORMALIZATION
               |
               v
      HYBRID DETECTION
               |
       +-------+--------+
       |       |        |
       v       v        v
     RULES    IQR   ISOLATION
                       FOREST
               |
               v
          RANDOM FOREST
               |
               v
        RISK ASSESSMENT
               |
               v
      INTERACTIVE DASHBOARD
               |
        +------+------+
        |             |
        v             v
   INVESTIGATION   VISUALIZATION
        |
        v
   SQLITE DATABASE
        |
        v
   REVIEW HISTORY
```

---

## Dashboard Modules

The LeakGuard AI dashboard is designed around the following sections:

| Module | Description |
|---|---|
| Data Ingestion | Uploads and processes financial datasets. |
| Data Preparation | Previews and normalizes extracted data. |
| Data Quality | Displays missing values, duplicates, and inconsistencies. |
| Financial Leakage Intelligence | Performs transaction anomaly detection and risk assessment. |
| Vendor Intelligence | Examines vendor-related transaction patterns. |
| Inventory Analysis | Identifies product pricing and inventory discrepancies. |
| AI Insights | Presents analytical observations from the detection results. |
| Investigation Panel | Allows users to review flagged transactions and record outcomes. |
| Dashboard Analytics | Displays KPIs, charts, graphs, and risk distributions. |

---

## Supported File Formats

The application is designed to process financial datasets in supported formats, including:

- CSV (`.csv`)
- Excel (`.xlsx`, `.xls`, `.xlsm`)
- PDF (`.pdf`)
- Word Documents (`.docx`)
- JSON (`.json`)

**Note:** The availability and quality of extracted information depend on the file structure. Structured transaction tables are preferred for accurate financial analysis. Scanned PDFs and unstructured documents may require additional extraction or preprocessing.

---

## Installation and Setup

### Prerequisites

Ensure that the following are installed:

- Python 3.10 or later
- Git
- Visual Studio Code (recommended)
- pip package manager

### Step 1: Clone the Repository

Open Terminal and execute:

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

### Step 2: Navigate to the Project Directory

```bash
cd LeakGuard-AI
```

Replace the folder name if your repository uses a different name.

### Step 3: Create a Virtual Environment

**macOS / Linux:**

```bash
python3 -m venv venv
```

Activate it:

```bash
source venv/bin/activate
```

**Windows:**

```bash
python -m venv venv
```

```bash
venv\Scripts\activate
```

### Step 4: Install Dependencies

```bash
pip install -r requirements.txt
```

---

## Running the Application

After installing the dependencies, execute:

```bash
streamlit run app_integrated.py
```

Streamlit will start the application and provide a local URL, usually:

```text
http://localhost:8501
```

Open the URL in your browser to access the LeakGuard AI dashboard.

### Updating the Project

To retrieve the latest changes from GitHub:

```bash
git pull origin main
```

---

## Project Structure

The following is an illustrative project organization. Actual filenames may vary depending on the repository version.

```text
LeakGuard-AI/
│
├── app_integrated.py
│
├── requirements.txt
│
├── README.md
│
├── modules/
│   ├── data_processing.py
│   ├── preprocessing.py
│   ├── anomaly_detection.py
│   ├── risk_scoring.py
│   ├── vendor_analysis.py
│   └── inventory_analysis.py
│
├── database/
│   └── investigation.db
│
├── assets/
│
└── sample_data/
```

---

## Risk Assessment

LeakGuard AI uses multiple detection signals to support transaction prioritization.

Risk indicators may include:

- Business rule violations.
- Statistical outliers.
- Machine learning anomaly predictions.
- Classification-based risk indicators.
- Vendor and inventory discrepancies.

The combined analysis helps users distinguish transactions requiring closer examination from ordinary records.

Risk scores are analytical indicators, not proof of fraud or confirmed financial leakage.

---

## Investigation Workflow

The investigation module supports a structured review process.

Users can:

1. Select a flagged transaction.
2. Examine its transaction details.
3. Review associated risk indicators.
4. Understand the reasons for flagging.
5. Record an investigation outcome.
6. Maintain the review history.

Investigation outcomes include:

- Confirmed Leakage
- Legitimate Transaction
- Requires Further Investigation

These outcomes provide a record of human review and can support future improvements to the detection workflow.

---

## Future Enhancements

Potential future improvements include:

- Enhanced supervised learning using verified investigator feedback.
- Additional anomaly detection algorithms.
- Improved extraction of complex and scanned financial documents.
- Advanced vendor intelligence and supplier risk profiling.
- Centralized database management.
- Automated downloadable investigation reports.
- Integration with accounting and enterprise financial systems.
- Improved scalability for larger datasets.
- Enhanced explainability of machine learning predictions.

---

## Limitations

- Detection results depend on the quality and completeness of uploaded data.
- Unusual transactions are not necessarily fraudulent.
- Random Forest predictions depend on the quality of the available training labels.
- Statistical thresholds may require adjustment for different financial datasets.
- File extraction accuracy varies according to document structure and formatting.
- Final verification of potential financial leakage requires human investigation.

---

## Contributing

Contributions, suggestions, and improvements are welcome.

To contribute:

1. Fork the repository.
2. Create a new feature branch.
3. Implement your changes.
4. Commit your changes.
5. Submit a pull request.

---

## Disclaimer

LeakGuard AI is an analytical decision-support application developed for identifying potential financial irregularities. It does not independently establish fraud, financial misconduct, or confirmed leakage. All flagged transactions and model-generated predictions should be reviewed and verified by authorized investigators.

---

**LeakGuard AI — Turning Financial Data into Actionable Intelligence.**


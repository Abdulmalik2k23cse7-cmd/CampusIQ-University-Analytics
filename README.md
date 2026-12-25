# CampusIQ — University Analytics & Academic Risk Intelligence

CampusIQ is a full-stack-style academic analytics prototype built with Python and Streamlit. It gives university administrators a single workspace to explore student records, monitor department performance, identify students who may need academic support, and export reports.

## Live demo

Deploy this repository on [Streamlit Community Cloud](https://share.streamlit.io/) using the main branch and app.py as the entry point. After deployment, add your public app URL here.

## Features

- Executive dashboard with student, attendance, marks, and risk KPIs.
- Student directory with create, search, filter, update, and delete operations.
- SQLite persistence for student records.
- Machine-learning risk estimation using a Random Forest classifier.
- Academic-risk bands and configurable risk threshold.
- Department scorecards, semester trends, distributions, and interactive Plotly charts.
- CSV, Excel, and PDF report downloads.
- Seeded fictional demo records so reviewers can explore immediately.
- Responsive Streamlit interface.

## Technology

Python 3.10+, Streamlit, SQLite, Pandas, NumPy, scikit-learn, Plotly, openpyxl, and ReportLab.

## Run locally

1. Clone this repository.
2. Create and activate a virtual environment.
3. Install dependencies:

   pip install -r requirements.txt

4. Start the application:

   streamlit run app.py

5. Open the local URL printed by Streamlit, usually http://localhost:8501.

## Deploy for a public demo

1. Push this repository to GitHub.
2. Sign in at https://share.streamlit.io/ with GitHub.
3. Select this repository, branch main, and main file path app.py.
4. Deploy. Streamlit will install packages from requirements.txt.
5. Copy the generated public URL into the Live demo section above.

## Demo data and persistence

On first launch, CampusIQ seeds 80 fictional student records into a local SQLite database. Changes made through the student directory are stored in campusiq.db for that running instance. Ephemeral cloud environments may reset local database files when the app restarts or redeploys. This demo does not include authentication or multi-tenant access control; do not enter real student records or sensitive personal information.

## Machine-learning methodology and limitations

The application trains a Random Forest classifier on a reproducible synthetic dataset at startup. The synthetic labels are generated from a transparent risk tendency based on attendance, marks, assignment completion, and absences. The displayed holdout accuracy measures performance on that synthetic dataset only. It is not evidence of real-world predictive validity.

For institutional use, replace the synthetic training process with approved, representative, consented historical data; define outcomes with academic stakeholders; evaluate fairness and calibration; validate on a temporally separated cohort; document limitations; and keep a human decision-maker in the loop. Predictions must never be used as the sole basis for disciplinary or academic decisions.

## Suggested presentation flow

1. Open Executive Overview and explain the institutional KPIs.
2. Open Student Directory and add or edit a fictional record.
3. Open Risk Intelligence and explain the factors and limitations.
4. Open Academic Analytics to compare departments and semester trends.
5. Download an Excel or PDF report from Reports & Export.

## Project structure

- app.py — Streamlit application, database layer, analytics, and model.
- requirements.txt — runtime dependencies.
- .gitignore — excludes local environments, caches, and the SQLite database.

## Author

Built as a university-level portfolio project demonstrating Python application development, database operations, data visualization, machine learning, and reporting.

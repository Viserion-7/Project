# E-Commerce Profitability & Management Decision-Support Studio

An interactive Streamlit web application built for business managers to diagnose e-commerce profitability drivers, reconcile revenue-to-contribution-profit waterfalls, simulate what-if operational and pricing interventions, and run goal-seeking analysis.

## Live Application & Repository

- **Live Streamlit App:** https://qm-agentic-ai-assignment.streamlit.app/
- **GitHub Repository:** https://github.com/Viserion-7/Project

## Runtime & Environment

- **Tested Python Version (Local & Cloud Deployment):** Python **3.13** (`3.13.17`)
- **Core Stack:** `streamlit`, `pandas`, `numpy`, `plotly`

> **Privacy & Classroom Use Notice:** Do **not** upload confidential, proprietary, or personally identifiable data. Uploaded CSV files are processed strictly in server memory for your active browser session only and are never written to disk, logged, cached across sessions, or sent to external services. Removing or replacing an uploaded file clears all associated session state.

## Features

1. **In-Memory CSV Upload & Data Quality Audit**
   - Accepts any compatible e-commerce orders CSV regardless of filename.
   - Standardizes city name variants (e.g., `Bangalore` -> `Bengaluru`), trims whitespace, deduplicates `Order_ID`s, parses dates and numerics, preserves missing `Customer_Rating` values without artificial zero imputation, and validates schema/values with clear error messages.
2. **Executive Overview & P&L Reconciliation**
   - Reconciles **Gross Sales -> Discounts -> Billed Net Sales -> Returned Order Refunds -> Realized Revenue -> COGS -> Delivery Cost -> Return Handling Cost -> Contribution Profit**.
   - Explicitly defines **Contribution Margin (%)** as `Contribution Profit / Realized Revenue * 100`.
   - Dynamically generates a **Management Insights** summary from the uploaded dataset.
3. **Diagnostic Profitability Drivers**
   - Interactive filters (Date Range, City, Category, Product, Sales Channel, Campaign, Return Status, Delivery SLA).
   - Campaign × Category margin heatmap, discount-band margin erosion, product margin vs. revenue scatter, return reason breakdown, and delivery delay impact on returns and customer ratings.
4. **What-If & Sensitivity Simulator**
   - Global or segment-targeted levers: discount reduction (pp), maximum discount cap (%), demand elasticity (% volume loss per 1 pp discount cut), return rate reduction (%), late delivery SLA improvement (%), outbound delivery cost reduction (%), and return handling cost reduction (%).
   - Accounts for Discount × Return and Return × Delivery SLA interactions multiplicatively to avoid double-counting.
5. **Goal-Seeking & Action Roadmap**
   - Searches for feasible pricing and operational lever combinations to achieve a target **Contribution Margin (%)** or **Contribution Profit (INR)** within specified bounds, distinguishing `already_achieved`, `achieved`, `proven_unattainable`, and `not_found`.

## Running Locally

### Windows (PowerShell)

```powershell
# 1. Create a Python 3.13 virtual environment (if not already present)
py -3.13 -m venv .venv

# 2. Install dependencies inside .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt

# 3. Launch the Streamlit application
.\.venv\Scripts\python.exe -m streamlit run app.py
```

### macOS / Linux

```bash
python3.13 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m streamlit run app.py
```

Open the local URL printed by Streamlit (typically `http://localhost:8501`) and upload a compatible CSV file via the sidebar.

## Cloud Deployment (Streamlit Community Cloud)

1. Push the repository (`app.py`, `src/`, `requirements.txt`, `.streamlit/config.toml`, `README.md`, `.gitignore`) to GitHub. Ensure local datasets such as `orders.csv` remain excluded by `.gitignore`.
2. In [Streamlit Community Cloud](https://share.streamlit.io/), click **New app** and select this GitHub repository and branch (`main`), with main file path `app.py`.
3. Under **Advanced settings**, select **Python 3.13**.
4. Deploy the app and upload a compatible CSV in the live UI. No API keys or secrets are required.

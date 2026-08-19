<div align="center">

# ✅ Six Sigma DMAIC Quality Dashboard

### Turn manufacturing defect data into measurable, ML-assisted quality decisions

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-Dashboard-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-Random%20Forest-F7931E?logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![Six Sigma](https://img.shields.io/badge/Six%20Sigma-DMAIC-2E8B57)](#-dmaic-workflow)

A practical Streamlit application that combines the **Six Sigma DMAIC framework** with a trained machine-learning pipeline to measure defects, predict their severity, identify risky process combinations, recommend improvements, and monitor process stability.

</div>

---

## 📌 Project overview

Quality teams often have defect records but no quick way to turn them into decisions. This project provides one interactive workflow for:

- Measuring defect volume, variety, inspection methods, and repair cost
- Performing Pareto analysis on common defect types
- Predicting `Critical`, `Moderate`, or `Minor` severity
- Ranking high-risk defect type and location combinations
- Suggesting targeted process-improvement actions
- Monitoring weekly defects using c-chart-style control limits
- Downloading predictions for further reporting

The dashboard was developed as an academic project for the **Six Sigma** subject and demonstrates how data analytics and machine learning can support DMAIC activities.

## 🔄 DMAIC workflow

```mermaid
flowchart LR
    A[📤 Upload defect CSV] --> D[🎯 Define]
    D --> M[📏 Measure]
    M -->|KPIs, distributions and Pareto| A1[🔎 Analyze]
    A1 -->|Random Forest severity prediction| I[🛠️ Improve]
    I -->|Target risky combinations| C[📈 Control]
    C -->|Weekly c-chart and KPI monitoring| M
```

| DMAIC phase | Dashboard support |
|---|---|
| 🎯 **Define** | Frames the problem as reducing severe, high-cost defects |
| 📏 **Measure** | Shows baseline KPIs, category distributions, and Pareto counts |
| 🔎 **Analyze** | Predicts severity and ranks defect type/location risk combinations |
| 🛠️ **Improve** | Recommends inspection, standard-work, cost-gate, and sampling actions |
| 📈 **Control** | Tracks weekly counts, center line, UCL, and LCL to flag unusual behavior |

## ✨ Features

### Define / Measure

- Total records, unique defect types, unique locations, and average repair cost
- Data preview and interactive charts
- Defect-type Pareto table with cumulative percentage

### Analyze with machine learning

- Batch severity prediction from an uploaded CSV
- Severity distribution and average repair cost by predicted class
- Critical-rate ranking for each defect type/location pair
- Per-row class probabilities when supported by the model
- Downloadable prediction results

### Improve / Control

- Data-informed improvement recommendations
- Weekly defect c-chart with calculated center line and control limits
- Automatic identification of out-of-control weeks
- Suggested KPIs for continued process monitoring

### Single prediction

- Quickly test one defect record
- View its predicted severity and class-confidence chart

## 🧠 Machine-learning pipeline

The included `severity_model.pkl` is a scikit-learn `Pipeline`:

```text
Categorical inputs ──► Imputation / One-hot encoding ──┐
                                                       ├──► Random Forest ──► Severity
Repair cost ─────────► Numeric preprocessing ──────────┘
```

- **Inputs:** `defect_type`, `defect_location`, `inspection_method`, `repair_cost`
- **Classifier:** Random Forest with 300 trees and `random_state=42`
- **Output classes:** `Critical`, `Moderate`, `Minor`
- **Target decoder:** `severity_label_encoder.pkl`

## 🚀 Run locally

### 1. Clone the repository

```bash
git clone https://github.com/ParthrChandurkar/six-sigma-dmaic-quality-dashboard.git
cd six-sigma-dmaic-quality-dashboard
```

### 2. Create a virtual environment

Python 3.10 or newer is recommended.

**Windows PowerShell**

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**macOS / Linux**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

The saved model was built with `scikit-learn==1.6.1`, which is pinned in `requirements.txt` to prevent model-compatibility warnings.

### 4. Start the dashboard

```bash
python -m streamlit run app.py
```

Streamlit will print a local URL, normally `http://localhost:8501`. Open it in a browser if it does not open automatically.

## 🧪 Try the included sample

1. Start the application.
2. Use **Upload Data** in the sidebar.
3. Select [`data/sample_defects.csv`](data/sample_defects.csv).
4. Move through the DMAIC sections using the sidebar navigation.
5. Open **Analyze (ML)** to generate predictions.
6. Open **Control** to inspect weekly behavior and control limits.

## 📄 Input CSV format

Column names are case-sensitive.

| Column | Required | Type | Example | Purpose |
|---|:---:|---|---|---|
| `defect_type` | ✅ | Text | `Structural` | Category of defect |
| `defect_location` | ✅ | Text | `Internal` | Area where the defect occurred |
| `inspection_method` | ✅ | Text | `Automated Testing` | Method used to find the defect |
| `repair_cost` | ✅ | Number | `4200` | Estimated or actual repair cost |
| `defect_date` | Optional | Date | `2025-01-14` | Enables weekly control monitoring |

Example:

```csv
defect_type,defect_location,inspection_method,repair_cost,defect_date
Cosmetic,Surface,Visual Inspection,350,2025-01-03
Functional,Component,Automated Testing,1850,2025-01-08
Structural,Internal,Manual Testing,4200,2025-01-14
```

## 🗂️ Repository structure

```text
six-sigma-dmaic-quality-dashboard/
├── app.py                         # Streamlit dashboard
├── data/
│   └── sample_defects.csv         # Ready-to-upload demonstration data
├── severity_model.pkl             # Trained preprocessing + classifier pipeline
├── severity_label_encoder.pkl     # Severity label decoder
├── requirements.txt               # Reproducible Python dependencies
├── .gitignore
└── README.md
```

## ⚠️ Scope and limitations

- The included model is intended for academic demonstration; validate it on representative organizational data before operational use.
- Model-training data, training code, and formal evaluation metrics are not included in the current version.
- Control limits use a c-chart approximation and assume comparable observation opportunities between weeks.
- A prediction indicates model-estimated risk and should support—not replace—engineering and quality-review decisions.

## 🔮 Possible enhancements

- Add the model-training and evaluation notebook
- Display confusion matrix, precision, recall, and feature importance
- Add date, product, plant, shift, and supplier filters
- Support process capability metrics such as Cp and Cpk
- Detect model and process drift
- Add authentication and persistent quality-data storage

## 👤 Author

**Parthr Chandurkar**

- GitHub: [@ParthrChandurkar](https://github.com/ParthrChandurkar)

---

<div align="center">
Built with 🐍 Python, 📊 Streamlit, and the ♻️ DMAIC mindset.
</div>

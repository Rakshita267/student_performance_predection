# Student Performance Prediction System

A beginner-friendly Streamlit and machine-learning project that estimates a student's possible final score using academic and study-habit indicators.

## Project structure

```text
student-performance-prediction/
├── app.py
├── requirements.txt
├── README.md
└── data/
    └── student_performance.csv
```

## Features

- Input study hours, attendance, previous score, completed assignments, and sleep hours.
- Estimate a possible final score using a Random Forest Regressor.
- Display a dataset preview and basic model evaluation metrics.

## Important dataset note

The included CSV is **synthetic demonstration data**, generated for this project. It is not collected from real students and does not establish that the model is accurate for real-world use. Do not use this demo to make grading, admission, disciplinary, or other high-impact decisions.

## Run locally

1. Install Python 3.10 or later.
2. Open a terminal in this project folder.
3. Create and activate a virtual environment (optional but recommended).
4. Install packages:

   ```bash
   pip install -r requirements.txt
   ```

5. Start the app:

   ```bash
   streamlit run app.py
   ```

6. Open the local URL shown in the terminal (usually `http://localhost:8501`).

## Deploy on Render

Create a **Web Service** connected to this GitHub repository.

- Runtime: Python 3
- Build command: `pip install -r requirements.txt`
- Start command: `streamlit run app.py --server.port $PORT --server.address 0.0.0.0`
- Root directory: leave blank if `app.py` is in the repository root.

Choose the Free instance if available. After deployment, open the `.onrender.com` URL shown by Render.

## Model

The app trains a `RandomForestRegressor` from the CSV when it starts. The app reports MAE and R² on a held-out test split. Since the dataset is synthetic, these metrics are only for demonstrating the workflow.

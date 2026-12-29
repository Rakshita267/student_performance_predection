import streamlit as st
import pandas as pd
from pathlib import Path
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score

st.set_page_config(page_title="Student Performance Prediction", page_icon="🎓", layout="centered")

DATA_PATH = Path(__file__).parent / "data" / "student_performance.csv"

@st.cache_data
def load_data():
    return pd.read_csv(DATA_PATH)

@st.cache_resource
def train_model(data):
    features = [
        "study_hours_per_day",
        "attendance_percent",
        "previous_score",
        "assignments_completed",
        "sleep_hours",
    ]
    X = data[features]
    y = data["final_score"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42
    )
    model = RandomForestRegressor(n_estimators=150, random_state=42)
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)
    mae = mean_absolute_error(y_test, predictions)
    r2 = r2_score(y_test, predictions)
    return model, mae, r2

st.title("🎓 Student Performance Prediction System")
st.write(
    "An educational machine-learning demo that estimates a possible final score "
    "from study habits and academic indicators."
)
st.info(
    "Demo note: The included dataset is synthetic (computer-generated), not real student records. "
    "This prediction is for learning and demonstration only, not for grading, admissions, or other high-impact decisions."
)

try:
    data = load_data()
    model, mae, r2 = train_model(data)
except Exception as exc:
    st.error(f"Could not load the dataset or train the model: {exc}")
    st.stop()

st.subheader("Enter student details")
with st.form("prediction_form"):
    c1, c2 = st.columns(2)
    with c1:
        study_hours = st.slider("Study hours per day", 0.0, 12.0, 3.0, 0.5)
        attendance = st.slider("Attendance (%)", 0, 100, 80)
        previous_score = st.slider("Previous exam score", 0, 100, 65)
    with c2:
        assignments = st.slider("Assignments completed (out of 10)", 0, 10, 7)
        sleep_hours = st.slider("Sleep hours per day", 0.0, 12.0, 7.0, 0.5)
    submitted = st.form_submit_button("Predict performance")

if submitted:
    input_data = pd.DataFrame([{
        "study_hours_per_day": study_hours,
        "attendance_percent": attendance,
        "previous_score": previous_score,
        "assignments_completed": assignments,
        "sleep_hours": sleep_hours,
    }])
    predicted = float(model.predict(input_data)[0])
    predicted = max(0.0, min(100.0, predicted))
    st.subheader("Estimated result")
    st.metric("Predicted final score", f"{predicted:.1f} / 100")
    if predicted >= 75:
        label = "Higher estimated performance range"
    elif predicted >= 50:
        label = "Middle estimated performance range"
    else:
        label = "Support may be helpful"
    st.success(label)
    st.caption("This is a model estimate, not a guaranteed result or a judgement of the student.")

with st.expander("Dataset preview"):
    st.dataframe(data.head(10), use_container_width=True)
    st.caption(f"Dataset contains {len(data)} synthetic demonstration records.")

with st.expander("Model information"):
    st.write("Algorithm: Random Forest Regressor")
    st.write(f"Mean Absolute Error on a held-out test split: {mae:.2f} points")
    st.write(f"R² on a held-out test split: {r2:.3f}")
    st.caption("Metrics are calculated on the included synthetic dataset and should not be treated as real-world validation.")

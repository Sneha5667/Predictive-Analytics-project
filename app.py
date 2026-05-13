
import streamlit as st
import pandas as pd
from utils.preprocessing import clean_data
from utils.model import train_linear_regression, forecast_future
from utils.visualization import plot_data

st.set_page_config(page_title="Predictive Analytics Dashboard", layout="wide")

st.title("📈 Predictive Analytics Using Historical Data")

uploaded_file = st.file_uploader("Upload CSV Dataset", type=["csv"])

if uploaded_file:
    df = pd.read_csv(uploaded_file)

    st.subheader("Dataset Preview")
    st.dataframe(df.head())

    df = clean_data(df)

    columns = df.select_dtypes(include=['number']).columns.tolist()

    if len(columns) >= 1:
        target = st.selectbox("Select Target Column", columns)

        if st.button("Train Model"):
            model, X_test, y_test, predictions, score = train_linear_regression(df, target)

            st.success(f"Model trained successfully! R² Score: {score:.2f}")

            st.subheader("Prediction Graph")
            fig = plot_data(y_test, predictions)
            st.pyplot(fig)

            future_steps = st.slider("Future Predictions", 1, 20, 5)

            future_preds = forecast_future(model, len(df), future_steps)

            future_df = pd.DataFrame({
                "Future Step": range(1, future_steps + 1),
                "Predicted Value": future_preds
            })

            st.subheader("Future Predictions")
            st.dataframe(future_df)

            csv = future_df.to_csv(index=False).encode("utf-8")

            st.download_button(
                "Download Predictions CSV",
                csv,
                "future_predictions.csv",
                "text/csv"
            )

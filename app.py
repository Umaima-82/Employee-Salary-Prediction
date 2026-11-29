
import streamlit as st
import pandas as pd
import pickle
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Page Configuration
st.set_page_config(
    page_title="Employee Salary Prediction",
    page_icon="💼",
    layout="wide"
)
st.markdown("""
<style>
.stApp {
    background-color: #000000;
    color: white;
}

[data-testid="stSidebar"] {
    background-color: #111111;
}

[data-testid="stMetric"] {
    background-color: #1c1c1c;
    padding: 15px;
    border-radius: 10px;
}

h1, h2, h3, p, label {
    color: white !important;
}
</style>
""", unsafe_allow_html=True)
# Load Model
with open("salary_model.pkl", "rb") as file:
    model = pickle.load(file)

# Load Dataset
df = pd.read_csv("employee_income(1).csv")

# Sidebar
st.sidebar.title("💼 Salary Analytics")

page = st.sidebar.radio(
    "Navigation",
    ["Dashboard Overview", "Salary Prediction"]
)

# Dashboard Title
st.title("💼 Employee Salary Prediction")
st.subheader("Employee Salary Analytics Dashboard")

st.write(
    "Analyze employee salary, age, experience "
    "and machine learning predictions."
)

st.divider()

# KPI Cards
total_employees = len(df)
average_salary = df["income"].mean()
average_age = df["age"].mean()
average_experience = df["experience"].mean()

col1, col2, col3, col4 = st.columns(4)

col1.metric("Total Employees", total_employees)
col2.metric("Average Salary", f"{average_salary:,.2f}")
col3.metric("Average Age", f"{average_age:.1f} Years")
col4.metric("Average Experience", f"{average_experience:.1f} Years")

st.divider()

# Dashboard Overview
if page == "Dashboard Overview":

    st.header("📊 Data Analysis")

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Salary Distribution")

        fig, ax = plt.subplots(figsize=(8, 4))
        sns.histplot(df["income"], bins=10, kde=True, ax=ax)
        ax.set_xlabel("Annual Income")
        ax.set_ylabel("Employees")
        st.pyplot(fig)
        plt.close(fig)

    with col2:
        st.subheader("Experience vs Salary")

        fig, ax = plt.subplots(figsize=(8, 4))
        sns.scatterplot(
            data=df,
            x="experience",
            y="income",
            ax=ax
        )
        ax.set_xlabel("Years of Experience")
        ax.set_ylabel("Annual Income")
        st.pyplot(fig)
        plt.close(fig)

    col3, col4 = st.columns(2)

    with col3:
        st.subheader("Age vs Salary")

        fig, ax = plt.subplots(figsize=(8, 4))
        sns.scatterplot(
            data=df,
            x="age",
            y="income",
            ax=ax
        )
        ax.set_xlabel("Age")
        ax.set_ylabel("Annual Income")
        st.pyplot(fig)
        plt.close(fig)

    with col4:
        st.subheader("Correlation Heatmap")

        fig, ax = plt.subplots(figsize=(8, 4))
        sns.heatmap(
            df.corr(numeric_only=True),
            annot=True,
            cmap="coolwarm",
            fmt=".2f",
            ax=ax
        )
        st.pyplot(fig)
        plt.close(fig)

    # Model Performance
    st.divider()
    st.header("🤖 Model Performance")

    X = df[["age", "experience"]]
    y = df["income"]

    predictions = model.predict(X)

    mae = mean_absolute_error(y, predictions)
    mse = mean_squared_error(y, predictions)
    rmse = np.sqrt(mse)
    r2 = r2_score(y, predictions)

    m1, m2, m3, m4 = st.columns(4)

    m1.metric("MAE", f"{mae:,.2f}")
    m2.metric("MSE", f"{mse:,.2f}")
    m3.metric("RMSE", f"{rmse:,.2f}")
    m4.metric("R² Score", f"{r2:.3f}")

    # Actual vs Predicted
    st.subheader("Actual vs Predicted Salary")

    fig, ax = plt.subplots(figsize=(10, 5))

    ax.plot(y.values, label="Actual Salary", marker="o")
    ax.plot(predictions, label="Predicted Salary", marker="x")

    ax.set_xlabel("Employee Index")
    ax.set_ylabel("Income")
    ax.legend()

    st.pyplot(fig)
    plt.close(fig)

    # Dataset
    st.divider()
    st.header("Employee Dataset")
    st.dataframe(df, use_container_width=True)

# Salary Prediction
elif page == "Salary Prediction":

    st.header("🔮 Predict Employee Salary")

    col1, col2 = st.columns(2)

    with col1:
        age = st.number_input(
            "Employee Age",
            min_value=18,
            max_value=70,
            value=30
        )

    with col2:
        experience = st.number_input(
            "Years of Experience",
            min_value=0,
            max_value=50,
            value=5
        )

    if st.button("Predict Salary", use_container_width=True):

        input_data = pd.DataFrame({
            "age": [age],
            "experience": [experience]
        })

        prediction = model.predict(input_data)[0]

        st.success("Prediction Completed!")

        st.metric(
            "Estimated Annual Salary",
            f"{prediction:,.2f}"
        )

        st.caption(
            "This is an estimated prediction from the trained model."
        )

    st.divider()

    st.info(
        "The model uses employee age and years of experience "
        "to estimate annual income."
    )

# Footer
st.divider()

st.caption(
    "Employee Salary Prediction | Linear Regression | "
    "Python | Pandas | Scikit-learn | Streamlit"
)




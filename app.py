
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import shap

artifacts = joblib.load("churn_deployment.pkl")
best_model = artifacts["model"]
feature_columns = artifacts["feature_columns"]

st.set_page_config(
    page_title="Customer Churn Prediction",
    page_icon="📊",
    layout="wide"
)

st.title("Customer Churn Prediction")
st.write("Predict whether a customer is likely to leave the company.")

st.divider()

with st.form("customer_form"):
    st.subheader("Customer Information")
    col1, col2 = st.columns(2)
    with col1:
        gender = st.selectbox("Gender", ["Female", "Male"])
        senior = st.selectbox("Senior Citizen", ["No", "Yes"])
        partner = st.selectbox("Partner", ["Yes", "No"])
        dependents = st.selectbox("Dependents", ["Yes", "No"])
        tenure = st.number_input("Tenure (months)", 0, 72, 12)
        phone = st.selectbox("Phone Service", ["Yes", "No"])
        multiple = st.selectbox(
            "Multiple Lines",
            ["Yes", "No", "No phone service"]
        )
        internet = st.selectbox(
            "Internet Service",
            ["DSL", "Fiber optic", "No"]
        )
        security = st.selectbox(
            "Online Security",
            ["Yes", "No", "No internet service"]
        )
        backup = st.selectbox(
            "Online Backup",
            ["Yes", "No", "No internet service"]
        )
        protection = st.selectbox(
            "Device Protection",
            ["Yes", "No", "No internet service"]
        )

    with col2:
        support = st.selectbox(
            "Tech Support",
            ["Yes", "No", "No internet service"]
        )
        tv = st.selectbox(
            "Streaming TV",
            ["Yes", "No", "No internet service"]
        )
        movies = st.selectbox(
            "Streaming Movies",
            ["Yes", "No", "No internet service"]
        )
        contract = st.selectbox(
            "Contract",
            ["Month-to-month", "One year", "Two year"]
        )
        paperless = st.selectbox(
            "Paperless Billing",
            ["Yes", "No"]
        )
        payment = st.selectbox(
            "Payment Method",
            [
                "Bank transfer (automatic)",
                "Credit card (automatic)",
                "Electronic check",
                "Mailed check"
            ]
        )
        monthly = st.number_input(
            "Monthly Charges", min_value=0.0, value=70.0
        )
        total = st.number_input(
            "Total Charges", min_value=0.0, value=840.0
        )
    submit = st.form_submit_button("Predict Churn")

# Prediction
if submit:

    customer = pd.DataFrame([{
        "gender": gender,
        "SeniorCitizen": 1 if senior == "Yes" else 0,
        "Partner": partner,
        "Dependents": dependents,
        "tenure": tenure,
        "PhoneService": phone,
        "MultipleLines": multiple,
        "InternetService": internet,
        "OnlineSecurity": security,
        "OnlineBackup": backup,
        "DeviceProtection": protection,
        "TechSupport": support,
        "StreamingTV": tv,
        "StreamingMovies": movies,
        "Contract": contract,
        "PaperlessBilling": paperless,
        "PaymentMethod": payment,
        "MonthlyCharges": monthly,
        "TotalCharges": total
    }])

    # Binary encoding
    binary_cols = [
        "Partner", "Dependents", "PhoneService",
        "PaperlessBilling"
    ]
    for col in binary_cols:
        customer[col] = customer[col].map({
            "Yes": 1, "No": 0
        })
    customer["gender"] = customer["gender"].map({
        "Female": 0, "Male": 1
    })

    # Feature engineering
    customer["TotalServices"] = customer[
        [
            "PhoneService", "MultipleLines",
            "OnlineSecurity", "OnlineBackup",
            "DeviceProtection", "TechSupport",
            "StreamingTV", "StreamingMovies"
        ]
    ].eq("Yes").sum(axis=1)
    customer["AvgMonthlySpending"] = (
        customer["TotalCharges"] /
        customer["tenure"].replace(0, np.nan)
    )
    customer["AvgMonthlySpending"] = (
        customer["AvgMonthlySpending"].fillna(0)
    )
    customer["IsNewCustomer"] = (
        customer["tenure"] <= 6
    ).astype(int)
    customer["IsLongTermCustomer"] = (
        customer["tenure"] >= 24
    ).astype(int)
    customer["IsMonthToMonth"] = (
        customer["Contract"] == "Month-to-month"
    ).astype(int)
    customer["HasInternetService"] = (
        customer["InternetService"] != "No"
    ).astype(int)
    customer["HasMultipleServices"] = (
        customer["TotalServices"] >= 3
    ).astype(int)
    customer["TenureGroup"] = pd.cut(
        customer["tenure"],
        bins=[-1, 12, 24, 48, float("inf")],
        labels=["New", "Medium", "Long", "Loyal"]
    )

    # One-hot encoding
    categorical_cols = [
        "MultipleLines", "InternetService",
        "OnlineSecurity", "OnlineBackup",
        "DeviceProtection", "TechSupport",
        "StreamingTV", "StreamingMovies",
        "Contract", "PaymentMethod", "TenureGroup"
    ]
    customer = pd.get_dummies(
        customer,
        columns=categorical_cols,
        dtype=int
    )

    # Matching training feature columns
    customer = customer.reindex(
        columns=feature_columns,
        fill_value=0
    )

    # Predict
    probability = best_model.predict_proba(customer)[0][1]
    if probability < 0.30:
        risk = "Low Risk"
    elif probability < 0.60:
        risk = "Medium Risk"
    else:
        risk = "High Risk"
    st.divider()
    st.subheader("Prediction Result")
    col1, col2 = st.columns(2)
    with col1:
        st.metric(
            "Churn Probability",
            f"{probability * 100:.2f}%"
        )
    with col2:
        st.metric("Risk Category", risk)
    st.progress(float(probability))
    if probability >= 0.60:
        st.error("This customer has a high predicted churn risk.")
    elif probability >= 0.30:
        st.warning("This customer has a medium predicted churn risk.")
    else:
        st.success("This customer has a low predicted churn risk.")

    # SHAP explanation
    st.divider()
    st.subheader("Factors Influencing This Prediction")
    try:
        scaler = best_model.named_steps["scaler"]
        rf_model = best_model.named_steps["model"]
        scaled_customer = scaler.transform(customer)
        explainer = shap.TreeExplainer(rf_model)
        shap_values = explainer.shap_values(scaled_customer)
        if isinstance(shap_values, list):
            customer_shap = shap_values[1][0]
        elif len(shap_values.shape) == 3:
            customer_shap = shap_values[0, :, 1]
        else:
            customer_shap = shap_values[0]
        explanation = pd.DataFrame({
            "Feature": feature_columns,
            "SHAP Value": customer_shap
        })
        explanation["Impact"] = np.where(
            explanation["SHAP Value"] > 0,
            "Increases churn risk",
            "Decreases churn risk"
        )
        explanation["Absolute Impact"] = (
            explanation["SHAP Value"].abs()
        )
        explanation = explanation.sort_values(
            "Absolute Impact",
            ascending=False
        )
        st.dataframe(
            explanation[
                ["Feature", "SHAP Value", "Impact"]
            ].head(10),
            use_container_width=True
        )
    except Exception as e:
        st.warning(f"SHAP explanation could not be generated: {e}")


# Churn Probability	Risk Category
# --------------------------------
# 0% – Below 30%	Low Risk
# 30% – Below 60%	Medium Risk
# 60% – 100%	High Risk

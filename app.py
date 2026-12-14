import streamlit as st

from src.prediction import load_model, predict_single


st.set_page_config(
    page_title="Credit Card Default Prediction",
    page_icon="💳",
    layout="centered"
)


@st.cache_resource
def initialize_model():
    return load_model()


st.title("Credit Card Default Prediction")
st.write(
    "Enter the credit and payment details below to predict "
    "the likelihood of next-month default."
)

try:
    model, metadata = initialize_model()
except Exception as error:
    st.error(f"Unable to load the model: {error}")
    st.stop()


months = [
    "September",
    "August",
    "July",
    "June",
    "May",
    "April"
]

repayment_columns = [
    "PAY_0",
    "PAY_2",
    "PAY_3",
    "PAY_4",
    "PAY_5",
    "PAY_6"
]

default_bills = [
    45000, 42000, 40000,
    38000, 35000, 32000
]

default_payments = [
    5000, 4500, 4000,
    3500, 3000, 3000
]

repayment_options = list(range(-2, 10))
repayment_labels = {
    -2: "-2 | Historical code",
    -1: "-1 | Paid duly",
    0: "0 | Historical code",
    1: "1 | One month delay",
    2: "2 | Two months delay",
    3: "3 | Three months delay",
    4: "4 | Four months delay",
    5: "5 | Five months delay",
    6: "6 | Six months delay",
    7: "7 | Seven months delay",
    8: "8 | Eight months delay",
    9: "9 | Nine or more months delay"
}

input_data = {}

with st.form("prediction_form"):
    input_data["LIMIT_BAL"] = st.number_input(
        "Credit limit (NT$)",
        min_value=1,
        value=150000,
        step=10000
    )

    st.write("Six-month payment history")

    for i, month in enumerate(months):
        st.markdown(f"**{month}**")
        repayment_col, bill_col, payment_col = st.columns(3)

        input_data[repayment_columns[i]] = repayment_col.selectbox(
            "Repayment status",
            options=repayment_options,
            index=2,
            format_func=lambda value: repayment_labels[value],
            key=f"repayment_{i}"
        )

        input_data[f"BILL_AMT{i + 1}"] = bill_col.number_input(
            "Bill amount (NT$)",
            value=default_bills[i],
            step=1000,
            key=f"bill_{i}"
        )

        input_data[f"PAY_AMT{i + 1}"] = payment_col.number_input(
            "Payment amount (NT$)",
            min_value=0,
            value=default_payments[i],
            step=500,
            key=f"payment_{i}"
        )

    submitted = st.form_submit_button(
        "Predict Default",
        type="primary"
    )


if submitted:
    try:
        with st.spinner("Generating prediction..."):
            result = predict_single(
                input_data=input_data,
                model=model,
                metadata=metadata
            )
        st.session_state["prediction_result"] = result
    except Exception as error:
        st.session_state.pop("prediction_result", None)
        st.error(f"Prediction failed: {error}")


if "prediction_result" in st.session_state:
    result = st.session_state["prediction_result"]

    if result["prediction"] == 1:
        st.warning("Prediction: Default")
    else:
        st.success("Prediction: Non-default")

    st.write(f"Predicted class: {result['predicted_class']}")
    st.write(f"Default score: {result['default_score']:.2%}")


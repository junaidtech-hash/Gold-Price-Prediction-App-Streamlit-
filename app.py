import streamlit as st
import pandas as pd
from sklearn.linear_model import LinearRegression

st.set_page_config(
    page_title="Gold Price Prediction",
    page_icon="💰",
    layout="centered"
)

st.markdown(
    """
    <style>

    .stApp {
        background: linear-gradient(135deg,#fff8dc,#ffe4b5);
    }

    /* Title styling */
    h1 {
        text-align: center;
        color: #b8860b;
    }

    /* Card style */
    .card {
        background-color: white;
        padding: 25px;
        border-radius: 15px;
        box-shadow: 0px 4px 15px rgba(0,0,0,0.1);
        margin-bottom: 20px;
    }

    /* Button styling */
    div.stButton > button {
        background-color: #d4af37;
        color: black;
        font-size: 18px;
        padding: 12px 28px;
        border-radius: 10px;
        border: none;
        width: 100%;
        transition: 0.3s;
    }

    div.stButton > button:hover {
        background-color: #b8962e;
        color: white;
        transform: scale(1.05);
    }

    /* Prediction result box */
    .result-box {
        background-color: #fff8dc;
        padding: 20px;
        border-radius: 10px;
        border: 2px solid #d4af37;
        text-align: center;
        font-size: 22px;
        font-weight: bold;
    }

    /* Sidebar style */
    [data-testid="stSidebar"] {
        background-color: #ffecb3;
        padding: 20px;
    }

    [data-testid="stSidebar"] h1, 
    [data-testid="stSidebar"] h2, 
    [data-testid="stSidebar"] h3 {
        color: #003366;
    }

    [data-testid="stSidebar"] p, 
    [data-testid="stSidebar"] span {
        color: #333333;
    }

    </style>
    """,
    unsafe_allow_html=True
)

st.title("💰 Gold Price Prediction App")
st.write("Predict **physical gold price** based on required grams")

df = pd.read_csv("gold.csv")

model = LinearRegression()

X = df[["gram"]]
Y = df[["price"]]

model.fit(X,Y)

st.markdown('<div class="card">', unsafe_allow_html=True)

st.header(" Enter Gold Quantity")

input_type = st.radio(
    "Choose input method",
    ["Number Input", "Slider"]
)

if input_type == "Number Input":
    gram = st.number_input(
        "Enter required gold (in grams)",
        min_value=1.0,
        max_value=1000.0
    )
else:
    gram = st.slider(
        "Select gold quantity (in grams)",
        min_value=1.0,
        max_value=1000.0
    )

pred = model.predict([[gram]])

if st.button("🔮 Predict Price"):
    st.subheader("💵 Estimated Gold Price:")
    st.markdown(f'<div class="result-box">{pred[0]}</div>', unsafe_allow_html=True)

st.markdown('</div>', unsafe_allow_html=True)

st.sidebar.header("🔧 App Controls")

st.sidebar.markdown("""
### ℹ️ About This App
This app is built on **current gold price data** and predicts physical gold prices
based on grams selected by the user.
""")

st.markdown("---")
st.caption("Built with ❤️ using Streamlit & Machine Learning")
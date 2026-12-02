import streamlit as st
import pandas as pd
import numpy as np
import pickle
import matplotlib.pyplot as plt
import seaborn as sns

st.title("Car price prediction")
with open("model.pickle", "rb") as file:
    loaded = pickle.load(file)

st.header("Car price prediction")
uploaded = st.file_uploader("Upload CSV file", type="csv")
if uploaded is not None:
    data = pd.read_csv(uploaded)
    cols = loaded["cat_columns"]
    encoded = loaded["encoder"].transform(data[cols])
    X = data.drop(columns=cols).join(encoded)
    X = X[loaded["feature_columns"]]
    predictions = loaded["model"].predict(X)
    data["predicted_price"] = predictions
    st.dataframe(data)

st.header("Model coefficients")
weights = pd.Series(
    loaded["model"].named_steps["ridge"].coef_, index=loaded["feature_columns"]
)
st.bar_chart(weights)

st.header("EDA")
df = pd.read_csv("eda_data.csv")
st.subheader("Price distribution")
fig, ax = plt.subplot()
sns.histplot(df["selling_price"], ax=ax)
st.pyplot(fig)

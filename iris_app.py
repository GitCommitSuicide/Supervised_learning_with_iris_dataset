import streamlit as st
import pandas as pd
import joblib
import datetime as dt

model = joblib.load('iris.pkl')
cols = joblib.load('iris_cols.pkl')

st.title("Iris Flower Type Classification")


sepal_length = st.number_input('Sepal Length', min_value=0.0 ,step=0.10)
sepal_width = st.number_input('Sepal Width', min_value=0.0 ,step=0.10)
petal_length = st.number_input('Petal Length', min_value=0.0 ,step=0.10)
petal_width = st.number_input('Petal Width', min_value=0.0 ,step=0.10)


input_dict ={
    'SepalLengthCm' : sepal_length,
    'SepalWidthCm':sepal_width,
    'PetalLengthCm':petal_length,
    'PetalWidthCm':petal_width
}
input_df = pd.DataFrame([input_dict])
name_dict = {
    1:'setosa',
    2:'versicolor',
    3:'virginica'
}
if st.button("Predict Type"):
    prediction = model.predict(input_df)[0]

    st.success(f"### Predicted Iris flower Type is   {name_dict[prediction]}")
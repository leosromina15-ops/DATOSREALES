import numpy as np
import streamlit as st
import pandas as pd

st.write(''' # Predicción de costos de actividades ''')
st.image("gastos.jpg", caption="Estimación del costo de una actividad.")

st.header('Datos de la actividad')

def user_input_features():
  # Entrada
  Presupuesto = st.number_input('Presupuesto:', min_value=0, value=0, step=1)
  Tiempo = st.number_input('Tiempo invertido (minutos):', min_value=0, value=0, step=1)
  Personas = st.number_input('Número de personas:', min_value=1, value=1, step=1)
  Tipo = st.selectbox('Tipo de actividad:', ['Transporte','Alimento','Recreativa','Académica','Doméstica'])
  Momento = st.selectbox('Momento del día:', ['Mañana','Tarde','Noche'])

  user_input_data = {
      'Presupuesto': Presupuesto,
      'Tiempo invertido': Tiempo,
      'No. de personas': Personas,
      'Tipo': Tipo,
      'Momento': Momento
  }

  features = pd.DataFrame(user_input_data, index=[0])
  return features

df = user_input_features()
prediccion = 0

# 👉 El archivo ya está arriba en tu proyecto, no se sube en la página
datos = pd.read_csv('DatosFinal.csv', encoding='latin-1')

X_num = datos[['Presupuesto','Tiempo invertido','No. de personas']]
X_cat = pd.get_dummies(datos[['Tipo','Momento']])
X = pd.concat([X_num, X_cat], axis=1)
y = datos['Costo']

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.30, random_state=0)
LR = LinearRegression()
LR.fit(X_train, y_train)

# Alinear columnas de entrada con las del modelo
X_input_num = df[['Presupuesto','Tiempo invertido','No. de personas']]
X_input_cat = pd.get_dummies(df[['Tipo','Momento']])
X_input = pd.concat([X_input_num, X_input_cat], axis=1)
X_input = X_input.reindex(columns=X.columns, fill_value=0)

prediccion = LR.predict(X_input)[0]

st.subheader('Cálculo del costo')
st.write('El costo estimado de la actividad es ', round(prediccion,2))

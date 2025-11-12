import streamlit as st
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor

# =============================
# 1. Entrenamiento del modelo con datos simulados
# =============================
np.random.seed(42)
n_samples = 200

humedad = np.random.uniform(40, 90, n_samples)
transito = np.random.uniform(500, 5000, n_samples)
tipo_suelo = np.random.choice([0, 1, 2], n_samples)
bagazo = np.random.uniform(10, 30, n_samples)
arena = np.random.uniform(40, 60, n_samples)
calhidra = 100 - (bagazo + arena)

resistencia = (
    0.05 * humedad +
    0.0005 * transito +
    (tipo_suelo * 2) +
    (bagazo * 0.3) +
    (arena * 0.2) +
    (calhidra * 0.25) +
    np.random.normal(0, 2, n_samples)
)

data = pd.DataFrame({
    'humedad': humedad,
    'transito': transito,
    'tipo_suelo': tipo_suelo,
    'bagazo': bagazo,
    'arena': arena,
    'calhidra': calhidra,
    'resistencia': resistencia
})

X = data[['humedad', 'transito', 'tipo_suelo', 'bagazo', 'arena', 'calhidra']]
y = data['resistencia']
model = RandomForestRegressor(n_estimators=100, random_state=42)
model.fit(X, y)

# =============================
# 2. Dashboard Streamlit
# =============================
st.title("App de Predicción de Resistencia de Mezcla Sostenible")
st.write("Ingrese condiciones locales y proporciones para estimar la resistencia (MPa)")

# Entradas del usuario
humedad_input = st.slider("Humedad (%)", 40.0, 90.0, 70.0)
transito_input = st.slider("Tránsito (vehículos/día)", 500.0, 5000.0, 3000.0)
tipo_suelo_input = st.selectbox("Tipo de suelo", options={"Arcilloso":0, "Arenoso":1, "Mixto":2})
bagazo_input = st.slider("Proporción Bagazo (%)", 10.0, 30.0, 20.0)
arena_input = st.slider("Proporción Arena (%)", 40.0, 60.0, 50.0)
calhidra_input = 100 - (bagazo_input + arena_input)

st.write(f"Proporción Calhidra calculada: {calhidra_input:.2f}%")

# Botón para predecir
if st.button("Calcular Resistencia"):
    nueva_condicion = pd.DataFrame({
        'humedad': [humedad_input],
        'transito': [transito_input],
        'tipo_suelo': [tipo_suelo_input],
        'bagazo': [bagazo_input],
        'arena': [arena_input],
        'calhidra': [calhidra_input]
    })
    prediccion = model.predict(nueva_condicion)[0]
    st.success(f"Resistencia estimada: {prediccion:.2f} MPa")

# Importancia de variables
importancias = model.feature_importances_
features = X.columns
st.subheader("Importancia de las variables")
st.bar_chart(pd.Series(importancias, index=features))

# =============================
# Instrucciones para despliegue:
# 1. Guardar este archivo como app.py
# 2. Instalar dependencias: pip install streamlit scikit-learn pandas numpy
# 3. Ejecutar localmente: streamlit run app.py
# 4. Para desplegar en Streamlit Cloud:
#    - Subir el archivo a un repositorio en GitHub
#    - Ir a https://streamlit.io/cloud y conectar el repositorio
# 5. Para Hugging Face Spaces:
#    - Crear un nuevo Space con tipo "Streamlit"
#    - Subir este archivo y requirements.txt con las dependencias

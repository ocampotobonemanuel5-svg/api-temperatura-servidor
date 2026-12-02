from pathlib import Path
import joblib
import pandas as pd
from sklearn.linear_model import LinearRegression

BASE_DIR = Path(__file__).resolve().parent
RUTA_MODELO = BASE_DIR / "modelo_temperatura.pkl"

# 1. Datos históricos de tiempo (horas) y temperatura (°C)
datos = {
    "tiempo": [1, 2, 3, 4, 5, 6, 7, 8],
    "temperatura": [25, 28, 31, 35, 38, 42, 45, 49],
}
df = pd.DataFrame(datos)

X = df[["tiempo"]]
y = df["temperatura"]

# 2. Entrenar modelo de regresión lineal
modelo = LinearRegression()
modelo.fit(X, y)

# 3. Guardar el modelo entrenado como archivo binario .pkl
joblib.dump(modelo, RUTA_MODELO)
print(f"Modelo guardado exitosamente en: {RUTA_MODELO}")

# 4. Comprobar que carga bien y predice
modelo_cargado = joblib.load(RUTA_MODELO)
prediccion = modelo_cargado.predict(pd.DataFrame({"tiempo": [10]}))[0]
print(f"Predicción de prueba para 10 horas: {prediccion:.2f} °C")
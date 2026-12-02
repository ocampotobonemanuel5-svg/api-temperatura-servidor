from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException, Query
import pandas as pd
from pydantic import BaseModel, Field
from sklearn.linear_model import LinearRegression

# Conjunto de datos históricos
DATOS_HISTORICOS = {
    "tiempo": [1, 2, 3, 4, 5, 6, 7, 8],
    "temperatura": [25, 28, 31, 35, 38, 42, 45, 49],
}


class PrediccionRequest(BaseModel):
    tiempo: float = Field(..., gt=0, description="Tiempo de funcionamiento en horas (mayor que 0)")


class PrediccionResponse(BaseModel):
    tiempo_horas: float
    temperatura_estimada_c: float
    ecuacion: str


@asynccontextmanager
async def lifespan(app: FastAPI):
    df = pd.DataFrame(DATOS_HISTORICOS)
    X = df[["tiempo"]]
    y = df["temperatura"]

    modelo = LinearRegression()
    modelo.fit(X, y)

    app.state.df = df
    app.state.modelo = modelo
    app.state.pendiente = float(modelo.coef_[0])
    app.state.intercepto = float(modelo.intercept_)
    app.state.r2 = float(modelo.score(X, y))
    yield


app = FastAPI(
    title="API Regresión Lineal - Temperatura de Servidor",
    description="API REST con FastAPI y Swagger para predecir temperatura (°C) según horas de funcionamiento.",
    version="1.0.0",
    lifespan=lifespan,
)


@app.get("/", tags=["General"])
def inicio():
    return {
        "status": "ok",
        "mensaje": "API de regresión lineal activa",
        "swagger": "/docs",
    }


@app.get("/modelo/resumen", tags=["Modelo"])
def resumen_modelo():
    m = app.state.pendiente
    b = app.state.intercepto
    r2 = app.state.r2
    return {
        "pendiente_m": round(m, 4),
        "intercepto_b": round(b, 4),
        "ecuacion": f"Ŷ = {b:.2f} + {m:.2f}X",
        "r2": round(r2, 4),
        "datos_historicos": app.state.df.to_dict(orient="records"),
    }


@app.get("/predecir", response_model=PrediccionResponse, tags=["Predicción"])
def predecir_get(
    tiempo: float = Query(..., gt=0, description="Horas de funcionamiento del servidor, por ejemplo 10")
):
    if tiempo <= 0:
        raise HTTPException(status_code=400, detail="El tiempo debe ser mayor que 0.")

    entrada = pd.DataFrame({"tiempo": [tiempo]})
    pred = float(app.state.modelo.predict(entrada)[0])
    m = app.state.pendiente
    b = app.state.intercepto

    return PrediccionResponse(
        tiempo_horas=tiempo,
        temperatura_estimada_c=round(pred, 2),
        ecuacion=f"Ŷ = {b:.2f} + {m:.2f}X",
    )


@app.post("/predecir", response_model=PrediccionResponse, tags=["Predicción"])
def predecir_post(payload: PrediccionRequest):
    entrada = pd.DataFrame({"tiempo": [payload.tiempo]})
    pred = float(app.state.modelo.predict(entrada)[0])
    m = app.state.pendiente
    b = app.state.intercepto

    return PrediccionResponse(
        tiempo_horas=payload.tiempo,
        temperatura_estimada_c=round(pred, 2),
        ecuacion=f"Ŷ = {b:.2f} + {m:.2f}X",
    )
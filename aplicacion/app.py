"""Aplicación de predicción del consumo eléctrico. Ejecutar con streamlit run app.py."""
from datetime import date
from functools import lru_cache
from math import cos, exp, pi, sin
from pathlib import Path

import joblib
import pandas as pd

CARPETA = Path(__file__).resolve().parent
ARCHIVOS = {"Comercial": "modelo_comercial.joblib", "Residencial": "modelo_residencial.joblib"}


@lru_cache(maxsize=2)
def cargar_modelo(sector):
    return joblib.load(CARPETA / ARCHIVOS[sector])


def predecir(sector, fecha, hora, temperatura, *, humedad=None, rocio=None,
             viento=None, superficie=None, tipo="Office"):
    """Construye las variables originales antes de aplicar el pipeline entrenado."""
    dia = fecha.weekday()
    angulo = 2 * pi * hora / 24
    fila = dict(hour=hora, dayofweek=dia, is_weekend=int(dia >= 5),
                hour_sin=sin(angulo), hour_cos=cos(angulo))
    if sector == "Residencial":
        fila.update(temperature=temperatura, humidity_rh=humedad, month=fecha.month)
    elif sector == "Comercial":
        humedad_calculada = 100 * exp(17.625 * rocio / (243.04 + rocio)
                                      - 17.625 * temperatura / (243.04 + temperatura))
        fila.update(air_temperature=temperatura, dew_temperature=rocio,
                    wind_speed=viento, square_feet=superficie,
                    humidity_rh=min(100, max(0, humedad_calculada)),
                    is_retail=int(tipo == "Retail"))
    else:
        raise ValueError("Selecciona Comercial o Residencial.")
    modelo = cargar_modelo(sector)
    datos = pd.DataFrame([fila]).loc[:, modelo.feature_names_in_]
    return float(modelo.predict(datos)[0])


def main():
    import streamlit as st

    st.set_page_config(page_title="Consumo eléctrico · UPAO", page_icon="⚡")
    st.title("Predicción del consumo eléctrico")
    sector = st.radio("Sector", ["Comercial", "Residencial"], horizontal=True)
    with st.form("prediccion_" + sector):
        izquierda, derecha = st.columns(2)
        fecha = izquierda.date_input("Fecha local", value=date(2016, 11, 7) if sector == "Comercial"
                                    else date(2010, 11, 7), min_value=date(2000, 1, 1),
                                    max_value=date(2100, 12, 31))
        hora = derecha.selectbox("Hora local", list(range(24)), index=12,
                                 format_func=lambda h: f"{h:02d}:00")
        temperatura = st.number_input("Temperatura del aire (°C)", -60.0, 60.0, 18.0)
        if sector == "Comercial":
            parametros = dict(tipo=st.selectbox("Tipo de edificio", ["Office", "Retail"]),
                              superficie=st.number_input("Superficie (pies cuadrados)", min_value=1.0,
                                                         value=20000.0),
                              rocio=st.number_input("Temperatura de rocío (°C)", -80.0, 60.0, 12.0),
                              viento=st.number_input("Velocidad del viento (m/s)", min_value=0.0,
                                                     value=3.0))
        else:
            parametros = dict(humedad=st.number_input("Humedad relativa (%)", 0.0, 100.0, 65.0))
        enviar = st.form_submit_button("Predecir consumo")
    if enviar:
        try:
            valor = predecir(sector, fecha, hora, temperatura, **parametros)
        except FileNotFoundError:
            st.error(f"Falta {ARCHIVOS[sector]} en la carpeta de la aplicación.")
            return
        if sector == "Comercial":
            st.metric("Energía estimada durante la hora", f"{valor:.2f} kWh")
        else:
            st.metric("Potencia media estimada durante la hora", f"{valor:.2f} kW")


if __name__ == "__main__":
    main()

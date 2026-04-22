import streamlit as st
import pandas as pd
import io
import re
import numpy as np

# GEOGRÁFICO
import geopandas as gpd
from shapely.geometry import Point
from sklearn.cluster import DBSCAN

st.title("Jornada Laboral Conductores - Nivel Pro Geográfico")

# ==============================
# CONFIGURACIÓN
# ==============================

HORAS_MAX_JORNADA = st.number_input("Horas máximas jornada", value=8.0)

HORAS_DESCANSO_LARGO = st.number_input("Horas descanso largo", value=4.0)
MIN_PAUSA = st.number_input("Pausa mínima (minutos)", value=34)
MIN_PARADA = st.number_input("Duración mínima parada (minutos)", value=17)

HORAS_MIN_PAUSA = MIN_PAUSA / 60
UMBRAL_PARADA_MIN = MIN_PARADA / 60

# ==============================
# CARGAR MUNICIPIOS (SHAPEFILE)
# ==============================

@st.cache_data
def cargar_municipios():
    gdf = gpd.read_file("data/municipios_colombia.shp")
    gdf = gdf.to_crs(epsg=4326)
    return gdf

municipios = cargar_municipios()

# ==============================
# FUNCIONES GEO
# ==============================

def extraer_coords(coord_str):
    try:
        lat, lon = coord_str.split(",")
        return float(lat), float(lon)
    except:
        return None, None

def asignar_municipio(df):
    df_geo = df.copy()

    df_geo["lat"], df_geo["lon"] = zip(*df_geo["Coordenadas"].apply(extraer_coords))

    df_geo = df_geo.dropna(subset=["lat", "lon"])

    geometry = [Point(xy) for xy in zip(df_geo["lon"], df_geo["lat"])]
    gdf_points = gpd.GeoDataFrame(df_geo, geometry=geometry, crs="EPSG:4326")

    joined = gpd.sjoin(gdf_points, municipios, how="left", predicate="within")

    # ⚠️ Ajusta este campo según tu shapefile
    joined["municipio"] = joined["NOMBRE_MPIO"].fillna("Sin municipio")

    return joined.drop(columns="geometry")

# ==============================
# CLUSTER DBSCAN
# ==============================

def aplicar_dbscan(df):

    coords = df[["lat", "lon"]].dropna().values

    if len(coords) < 10:
        df["cluster"] = -1
        return df

    db = DBSCAN(eps=0.001, min_samples=10).fit(coords)

    df.loc[df[["lat","lon"]].dropna().index, "cluster"] = db.labels_

    return df

# ==============================
# UBICACIÓN PRINCIPAL PRO
# ==============================

def calcular_ubic_principal(grupo):

    g = grupo.copy()

    def peso(row):
        if row["estado"] in ["ralenti", "apagado"]:
            return row["delta_horas"] * 2
        return row["delta_horas"]

    g["peso"] = g.apply(peso, axis=1)

    resumen = g.groupby("municipio").agg({
        "peso": "sum",
        "delta_horas": "sum"
    })

    if len(resumen) == 0:
        return ""

    resumen["score"] = resumen["peso"] * 0.7 + resumen["delta_horas"] * 0.3

    return resumen.sort_values("score", ascending=False).index[0]

# ==============================
# SUBIR ARCHIVOS
# ==============================

files = st.file_uploader("Sube archivos CSV", accept_multiple_files=True)

if files:

    lista_df = []

    for file in files:
        df_temp = pd.read_csv(file, sep=";", encoding="utf-8")

        df_temp.columns = df_temp.columns.str.strip()

        df_temp = df_temp.rename(columns={
            "Fecha y Hora": "fecha_hora",
            "Velocidad": "velocidad",
            "Ignicion*": "ignicion",
            "Conductor": "conductor"
        })

        df_temp["vehiculo"] = file.name[:6].upper()

        lista_df.append(df_temp)

    df = pd.concat(lista_df, ignore_index=True)

    # ==============================
    # LIMPIEZA
    # ==============================

    df["fecha_hora"] = pd.to_datetime(df["fecha_hora"], errors="coerce")

    df["ignicion"] = df["ignicion"].astype(str).str.lower().str.strip()
    df["ignicion_on"] = df["ignicion"].isin(["encendido"])

    df["velocidad"] = (
        df["velocidad"]
        .astype(str)
        .str.replace(",", ".", regex=False)
        .str.extract(r"(\d+\.?\d*)")[0]
    )

    df["velocidad"] = pd.to_numeric(df["velocidad"], errors="coerce").fillna(0)

    df = df.sort_values(by=["vehiculo", "fecha_hora"]).reset_index(drop=True)

    df["fecha"] = df["fecha_hora"].dt.date

    # ==============================
    # GEO PROCESO
    # ==============================

    df = asignar_municipio(df)
    df = aplicar_dbscan(df)

    # ==============================
    # ESTADOS
    # ==============================

    def clasificar_estado(row):
        if row["ignicion_on"] and row["velocidad"] > 0:
            return "conduciendo"
        elif row["ignicion_on"]:
            return "ralenti"
        return "apagado"

    df["estado"] = df.apply(clasificar_estado, axis=1)

    # ==============================
    # TIEMPOS
    # ==============================

    df["fecha_siguiente"] = df.groupby("vehiculo")["fecha_hora"].shift(-1)

    df["delta_horas"] = (
        df["fecha_siguiente"] - df["fecha_hora"]
    ).dt.total_seconds() / 3600

    df["delta_horas"] = df["delta_horas"].fillna(0)

    # ==============================
    # KPIs
    # ==============================

    kpis_list = []

    for (vehiculo, fecha), grupo in df.groupby(["vehiculo", "fecha"]):

        conductor = grupo["conductor"].dropna().iloc[0] if "conductor" in grupo else "N/A"

        inicio_jornada = grupo.loc[grupo["ignicion_on"], "fecha_hora"].min()
        fin_jornada = grupo.loc[grupo["ignicion_on"], "fecha_hora"].max()

        horas_conduccion = grupo.loc[grupo["estado"] == "conduciendo", "delta_horas"].sum()
        horas_ralenti = grupo.loc[grupo["estado"] == "ralenti", "delta_horas"].sum()

        horas_trabajo = horas_conduccion + horas_ralenti

        # UBICACIONES
        ubic_inicio = grupo.loc[grupo["fecha_hora"] == inicio_jornada, "municipio"].iloc[0] if pd.notna(inicio_jornada) else ""
        ubic_fin = grupo.loc[grupo["fecha_hora"] == fin_jornada, "municipio"].iloc[0] if pd.notna(fin_jornada) else ""
        ubic_principal = calcular_ubic_principal(grupo)

        # PARADAS
        paradas = grupo[
            (grupo["estado"].isin(["ralenti", "apagado"])) &
            (grupo["delta_horas"] >= UMBRAL_PARADA_MIN)
        ]

        numero_paradas = len(paradas)

        # DESCANSOS
        horas_descanso = grupo[
            (grupo["estado"] == "apagado") &
            (grupo["delta_horas"] >= HORAS_DESCANSO_LARGO)
        ]["delta_horas"].sum()

        horas_pausa = grupo[
            (grupo["estado"] == "apagado") &
            (grupo["delta_horas"] >= HORAS_MIN_PAUSA) &
            (grupo["delta_horas"] < HORAS_DESCANSO_LARGO)
        ]["delta_horas"].sum()

        horas_extra = max(0, horas_trabajo - HORAS_MAX_JORNADA)

        kpis_list.append({
            "conductor": conductor,
            "vehiculo": vehiculo,
            "fecha": fecha,
            "origen": "",
            "destino": "",
            "ubicacion": ubic_fin,
            "inicio_jornada": inicio_jornada,
            "fin_jornada": fin_jornada,
            "numero_paradas": numero_paradas,
            "horas_trabajo": horas_trabajo,
            "horas_conduccion": horas_conduccion,
            "horas_descanso": horas_descanso,
            "horas_pausa": horas_pausa,
            "horas_ralenti": horas_ralenti,
            "ubic_principal": ubic_principal
        })

    kpis = pd.DataFrame(kpis_list).round(2)

    kpis["inicio_jornada"] = pd.to_datetime(kpis["inicio_jornada"]).dt.strftime("%I:%M %p").str.lstrip("0")
    kpis["fin_jornada"] = pd.to_datetime(kpis["fin_jornada"]).dt.strftime("%I:%M %p").str.lstrip("0")

    st.dataframe(kpis)

    # ==============================
    # EXPORTAR
    # ==============================

    buffer = io.BytesIO()

    with pd.ExcelWriter(buffer, engine="openpyxl") as writer:

        kpis.to_excel(writer, index=False, sheet_name="Resumen")

    st.download_button(
        "Descargar Excel",
        buffer,
        "reporte.xlsx"
    )

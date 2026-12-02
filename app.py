"""
Interfaz para explorar y recomendar escenarios de precio
Reto Arca Continental - Optimizacion estocastica

Uso:
  streamlit run app.py
"""

import tempfile
import os

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

import optimizador_portafolio as op
import montecarlo_portafolios as mc

st.set_page_config(page_title="Recomendador de escenarios de precio", layout="wide")

NOMBRES = {"revenue": "Revenue", "volume": "Volume", "valueshare": "Value Share"}


# ----------------------------------------------------------------------------
# Funciones con cache
# ----------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def cargar(archivo):
    return pd.read_csv(archivo)


@st.cache_data(show_spinner=False)
def preparar(df):
    return op.preparar_escenarios(df)


def optimizar(df, objetivo, wpi_max, wpi_min, semilla, usar_milp=False):
    grupos, base = preparar(df)
    ev = op.Evaluador(grupos, base, wpi_max, wpi_min)
    s_g = op.greedy(ev, objetivo)
    s_ag, hist = op.algoritmo_genetico(ev, objetivo, semilla=semilla, sol_inicial=s_g)
    s_ex = op.milp_exacto(ev, objetivo) if usar_milp else None
    return ev, s_ag, s_ex, hist


@st.cache_data(show_spinner=False)
def optimizar_cache(df, objetivo, wpi_max, wpi_min, semilla, usar_milp):
    ev, s_ag, s_ex, hist = optimizar(df, objetivo, wpi_max, wpi_min, semilla, usar_milp)
    return s_ag, s_ex, hist


def rango_wpi(df):
    grupos, base = preparar(df)
    d = [g["DELTA"].to_numpy() for g in grupos]
    return (sum(x.min() for x in d) / base["RBASE_WPI"],
            sum(x.max() for x in d) / base["RBASE_WPI"])


def cambios(ind, base):
    return {
        "WPI (%)": 100 * ind["WPI"],
        "Revenue (%)": 100 * (ind["Revenue"] / base["R"] - 1),
        "Volume (%)": 100 * (ind["Volume"] / base["Q"] - 1),
        "Value Share (pp)": 100 * (ind["ValueShare"] - base["VS"]),
    }


def tabla_escenarios(g):
    """Indicadores de cada escenario de un grupo frente a su propio caso base."""
    t = pd.DataFrame({
        "escenario": g[op.COL_ESC],
        "WPI grupo (%)": 100 * g["DELTA"] / g["RB"],
        "Revenue (%)": 100 * (g["R"] / g["RB"] - 1),
        "Volume (%)": 100 * (g["Q"] / g["QB"] - 1),
        "Value Share (pp)": 100 * (g["VS"] - g["VSB"]),
    })
    if op.COL_ID_OPT in g.columns:
        t.insert(1, "id_optimizacion", g[op.COL_ID_OPT])
    return t


# ----------------------------------------------------------------------------
# Barra lateral
# ----------------------------------------------------------------------------
st.sidebar.title("Configuración")
archivo = st.sidebar.file_uploader("CSV de resultados de optimización", type="csv")
if archivo is None and os.path.exists("resultados_optimizacion.csv"):
    archivo = "resultados_optimizacion.csv"

st.title("Recomendador de escenarios de precio")
st.caption("Selección de un escenario por grupo territorio-categoría sujeta al WPI global")

if archivo is None:
    st.info("Sube el CSV de resultados de optimización en la barra lateral para empezar.")
    st.stop()

with st.spinner("Cargando datos..."):
    df = cargar(archivo)
    faltan = [c for c in [op.COL_TERR, op.COL_CAT, op.COL_ESC, op.COL_PB, op.COL_PS,
                          op.COL_QB, op.COL_QO, op.COL_VSB, op.COL_VSO] if c not in df.columns]
    if faltan:
        st.error(f"Faltan columnas en el CSV: {', '.join(faltan)}")
        st.stop()
    grupos, base = preparar(df)

wpi_lo, wpi_hi = rango_wpi(df)
_inv = {v: k for k, v in NOMBRES.items()}
objetivo = _inv[st.sidebar.selectbox("Objetivo a maximizar", list(NOMBRES.values()), index=2)]
wpi_max = st.sidebar.slider("WPI máximo (%)", 0.0, float(np.ceil(100 * wpi_hi)), 5.0, 0.25) / 100
usar_min = st.sidebar.checkbox("Exigir WPI mínimo")
wpi_min = (st.sidebar.slider("WPI mínimo (%)", 0.0, max(100 * wpi_max, 0.25), 0.0, 0.25) / 100
           if usar_min else None)
semilla = st.sidebar.number_input("Semilla", value=42, step=1)
st.sidebar.caption(f"WPI alcanzable con los datos: {100 * wpi_lo:.2f}% a {100 * wpi_hi:.2f}%")

if wpi_lo > wpi_max or (wpi_min is not None and wpi_hi < wpi_min):
    st.error("El problema es infactible con este rango de WPI. Ajusta los límites.")
    st.stop()

tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "Recomendación", "Comparar objetivos", "Escenarios por grupo",
    "Sensibilidad al WPI", "Riesgo Monte Carlo"])

# ----------------------------------------------------------------------------
# 1. Recomendacion
# ----------------------------------------------------------------------------
with tab1:
    usar_milp = st.checkbox("Validar contra el MILP exacto", value=False,
                            disabled=objetivo == "valueshare",
                            help="Solo aplica para Revenue y Volume")
    with st.spinner("Optimizando..."):
        s_ag, s_ex, hist = optimizar_cache(df, objetivo, wpi_max, wpi_min, int(semilla), usar_milp)
    ev = op.Evaluador(grupos, base, wpi_max, wpi_min)
    res = cambios(ev.indicadores(s_ag), base)

    st.subheader(f"Portafolio recomendado al maximizar {NOMBRES[objetivo]}")
    c = st.columns(4)
    c[0].metric("WPI", f"{res['WPI (%)']:.2f}%", f"tope {100 * wpi_max:.2f}%", delta_color="off")
    c[1].metric("Revenue vs base", f"{res['Revenue (%)']:+.3f}%")
    c[2].metric("Volume vs base", f"{res['Volume (%)']:+.3f}%")
    c[3].metric("Value Share vs base", f"{res['Value Share (pp)']:+.3f} pp")

    if s_ex is not None:
        ex = cambios(ev.indicadores(s_ex), base)
        clave = "Revenue (%)" if objetivo == "revenue" else "Volume (%)"
        st.caption(f"MILP exacto: {ex[clave]:+.4f}%. Diferencia con el algoritmo genético: "
                   f"{ex[clave] - res[clave]:.4f} puntos.")

    filas = []
    for g, s in zip(grupos, s_ag):
        t = tabla_escenarios(g)
        fila = t.iloc[s].to_dict()
        terr, cat = g["grupo"].iloc[0].split("|")
        filas.append({"territorio": terr, "categoria": cat, **fila,
                      "escenarios disponibles": len(g)})
    sel = pd.DataFrame(filas)
    st.markdown("**Escenario elegido en cada grupo**, con su efecto frente al caso base del grupo")
    st.dataframe(sel.round(3), hide_index=True, width="stretch")
    st.download_button("Descargar selección en CSV", sel.to_csv(index=False).encode("utf-8"),
                       f"seleccion_{objetivo}.csv", "text/csv")

    with st.expander("Convergencia del algoritmo genético"):
        st.line_chart(pd.DataFrame({"Mejor aptitud": hist}), x_label="Generación")

# ----------------------------------------------------------------------------
# 2. Comparar objetivos
# ----------------------------------------------------------------------------
with tab2:
    st.subheader("Mejor portafolio de cada objetivo")
    filas = []
    for obj in NOMBRES:
        s, _, _ = optimizar_cache(df, obj, wpi_max, wpi_min, int(semilla), False)
        filas.append({"Objetivo": NOMBRES[obj], **cambios(ev.indicadores(s), base)})
    comp = pd.DataFrame(filas)
    st.dataframe(comp.round(3), hide_index=True, width="stretch")

    largo = comp.melt("Objetivo", var_name="Indicador", value_name="Cambio")
    largo = largo[largo["Indicador"] != "WPI (%)"]
    graf = alt.Chart(largo).mark_bar().encode(
        x=alt.X("Objetivo:N", title=None, sort=["Revenue", "Volume", "Value Share"], axis=alt.Axis(labelAngle=0)),
        y=alt.Y("Cambio:Q", title="Cambio vs base"),
        color=alt.Color("Objetivo:N", legend=None, sort=["Revenue", "Volume", "Value Share"]),
        column=alt.Column("Indicador:N", title=None,
                          sort=["Revenue (%)", "Volume (%)", "Value Share (pp)"]),
    ).properties(width=200, height=260).resolve_scale(y="independent")
    st.altair_chart(graf)

    mejora_todo = comp[(comp["Revenue (%)"] > 0) & (comp["Volume (%)"] > -2)
                       & (comp["Value Share (pp)"] > 0)]
    if not mejora_todo.empty:
        st.success("Mejoran Revenue y Value Share sin perder más de 2% de volumen: "
                   + ", ".join(mejora_todo["Objetivo"]))

# ----------------------------------------------------------------------------
# 3. Escenarios por grupo
# ----------------------------------------------------------------------------
with tab3:
    st.subheader("Ranking de escenarios dentro de un grupo")
    nombres_g = [g["grupo"].iloc[0].replace("|", " · ") for g in grupos]
    k = nombres_g.index(st.selectbox("Grupo", nombres_g))
    orden = st.selectbox("Ordenar por", ["Revenue (%)", "Volume (%)", "Value Share (pp)",
                                         "WPI grupo (%)"])
    t = tabla_escenarios(grupos[k])
    t["elegido"] = np.arange(len(t)) == s_ag[k]
    asc = orden == "WPI grupo (%)"
    st.dataframe(t.sort_values(orden, ascending=asc).round(3), hide_index=True,
                 width="stretch", height=320)

    st.markdown("**Cada punto es un escenario.** El elegido por el optimizador aparece resaltado.")
    eje_y = st.radio("Eje vertical", ["Revenue (%)", "Volume (%)", "Value Share (pp)"],
                     horizontal=True)
    pts = alt.Chart(t).mark_circle(size=60).encode(
        x=alt.X("WPI grupo (%):Q"),
        y=alt.Y(f"{eje_y}:Q"),
        color=alt.condition("datum.elegido", alt.value("#d62728"), alt.value("#9ab")),
        size=alt.condition("datum.elegido", alt.value(220), alt.value(50)),
        tooltip=list(t.columns),
    ).properties(height=380)
    st.altair_chart(pts, width="stretch")
    st.caption("El escenario elegido no siempre es el mejor del grupo por sí solo, porque el "
               "WPI se reparte entre todos los grupos.")

# ----------------------------------------------------------------------------
# 4. Sensibilidad al WPI
# ----------------------------------------------------------------------------
with tab4:
    st.subheader("Cómo cambia el resultado según el tope del WPI")
    topes_txt = st.text_input("Topes de WPI a evaluar (%)", "2, 3, 4, 5")
    if st.button("Calcular sensibilidad"):
        topes = [float(x) / 100 for x in topes_txt.split(",") if x.strip()]
        filas = []
        barra = st.progress(0.0)
        for i, w in enumerate(topes):
            for obj in ["revenue", "valueshare"]:
                if wpi_lo > w:
                    continue
                s, _, _ = optimizar_cache(df, obj, w, None, int(semilla), False)
                evw = op.Evaluador(grupos, base, w)
                filas.append({"WPI máximo (%)": 100 * w, "Objetivo": NOMBRES[obj],
                              **cambios(evw.indicadores(s), base)})
            barra.progress((i + 1) / len(topes))
        sens = pd.DataFrame(filas)
        st.dataframe(sens.round(3), hide_index=True, width="stretch")
        ind = st.radio("Indicador", ["Revenue (%)", "Volume (%)", "Value Share (pp)",
                                     "WPI (%)"], horizontal=True, key="ind_sens")
        st.altair_chart(alt.Chart(sens).mark_line(point=True).encode(
            x="WPI máximo (%):Q", y=f"{ind}:Q", color="Objetivo:N").properties(height=320),
            width="stretch")

# ----------------------------------------------------------------------------
# 5. Riesgo Monte Carlo
# ----------------------------------------------------------------------------
with tab5:
    st.subheader("Riesgo de los mejores portafolios bajo incertidumbre en la demanda")
    c = st.columns(4)
    mc.SIGMA_MERCADO = c[0].number_input("σ mercado", 0.0, 1.0, 0.05, 0.01)
    mc.SIGMA_PRODUCTO = c[1].number_input("σ producto", 0.0, 1.0, 0.03, 0.01)
    mc.SIGMA_RESPUESTA = c[2].number_input("σ respuesta al precio", 0.0, 2.0, 0.30, 0.05)
    top_k = c[3].number_input("Portafolios por objetivo", 1, 10, 3)

    if st.button("Correr simulación"):
        with st.spinner("Generando portafolios y simulando..."):
            with tempfile.TemporaryDirectory() as tmp:
                port, _ = op.exportar_portafolios(df, wpi_max, int(top_k), int(semilla),
                                                  os.path.join(tmp, "port.csv"))
            tabla, _, base_abs, n = mc.correr(df, port, int(semilla))
        st.caption(f"{n:,} corridas con números aleatorios comunes")

        cols = ["objetivo", "dRevenue (%) media", "dVolume (%) media", "dValueShare (pp) media",
                "P(Revenue > base)", "P(Volume < -2%)", "P(Value Share > base)"]
        vista = tabla.drop(index="base")[cols].copy()
        vista["objetivo"] = vista["objetivo"].map(NOMBRES)
        for p in ["P(Revenue > base)", "P(Volume < -2%)", "P(Value Share > base)"]:
            vista[p] = (100 * vista[p].astype(float)).round(1).astype(str) + "%"
        st.dataframe(vista.round(3), width="stretch")

        intervalos = tabla.drop(index="base").reset_index(names="portafolio")
        ind = "dRevenue (%)"
        rango = alt.Chart(intervalos).mark_rule(strokeWidth=2).encode(
            y=alt.Y("portafolio:N", sort=None, title=None),
            x=alt.X(f"{ind} P5:Q", title="Cambio en Revenue vs base (%), P5 a P95"),
            x2=f"{ind} P95:Q", color=alt.Color("objetivo:N", title="Objetivo"))
        punto = alt.Chart(intervalos).mark_point(filled=True, size=60).encode(
            y=alt.Y("portafolio:N", sort=None), x=f"{ind} media:Q",
            color="objetivo:N")
        st.altair_chart((rango + punto).properties(height=24 * len(intervalos)),
                        width="stretch")
        st.download_button("Descargar resultados de la simulación",
                           tabla.to_csv().encode("utf-8"), "resultados_montecarlo.csv",
                           "text/csv")

"""
Interfaz para explorar y recomendar escenarios de precio
Reto Arca Continental - Optimizacion estocastica

Uso:
  streamlit run app.py
"""

import os
import tempfile

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

import montecarlo_portafolios as mc
import optimizador_portafolio as op

st.set_page_config(page_title="Recomendador de escenarios de precio", layout="wide")

NOMBRES = {"revenue": "Revenue", "volume": "Volume", "valueshare": "Value Share"}


# ----------------------------------------------------------------------------
# Funciones de calculo
# ----------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def cargar(archivo):
    return pd.read_csv(archivo)


@st.cache_data(show_spinner=False)
def preparar(df):
    return op.preparar_escenarios(df)


def construir(df, wpi_max, wpi_min, restr, por_grupo):
    """Arma el Evaluador con todas las restricciones.
    restr: tupla de (nombre, valor) con vol_min, rev_min, vs_min
    por_grupo: tupla de (grupo, wpi_max_grupo, escenario_fijo)"""
    grupos, base = preparar(df)
    wpi_g = {g: w for g, w, _ in por_grupo if w is not None}
    fijo = {g: e for g, _, e in por_grupo if e is not None}
    filtrados, vacios = op.filtrar_grupos(grupos, wpi_g, fijo)
    ev = op.Evaluador(filtrados, base, wpi_max, wpi_min, **dict(restr))
    return ev, vacios


@st.cache_data(show_spinner=False)
def resolver(df, objetivo, wpi_max, wpi_min, restr, por_grupo, semilla, validar):
    """Algoritmo genetico con busqueda local; opcionalmente valida con el metodo exacto
    y se queda con la mejor solucion factible."""
    ev, vacios = construir(df, wpi_max, wpi_min, restr, por_grupo)
    if vacios:
        return {"error": "grupos", "vacios": vacios}
    _, s_ag, hist = op.resolver(ev, objetivo, semilla)
    s_ex = op.milp_exacto(ev, objetivo) if validar else None

    out = {"ag": s_ag, "exacto": s_ex, "hist": hist, "final": s_ag, "metodo": "Algoritmo genético"}
    fit_ag = ev.fitness(s_ag, objetivo)[0]
    if s_ex is not None and ev.fitness(s_ex, objetivo)[0] > fit_ag + 1e-12:
        out["final"], out["metodo"] = s_ex, "Método exacto"
    out["factible"] = ev.factible(out["final"])
    if validar and s_ex is None:
        out["factible"] = False  # el exacto demuestra que no hay solucion factible
    return out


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
        "escenario": g[op.COL_ESC].to_numpy(),
        "WPI grupo (%)": (100 * g["DELTA"] / g["RB"]).to_numpy(),
        "Revenue (%)": (100 * (g["R"] / g["RB"] - 1)).to_numpy(),
        "Volume (%)": (100 * (g["Q"] / g["QB"] - 1)).to_numpy(),
        "Value Share (pp)": (100 * (g["VS"] - g["VSB"])).to_numpy(),
    })
    if op.COL_ID_OPT in g.columns:
        t.insert(1, "id_optimizacion", g[op.COL_ID_OPT].to_numpy())
    return t


# ----------------------------------------------------------------------------
# Carga de datos
# ----------------------------------------------------------------------------
st.sidebar.title("Configuración")
archivo = st.sidebar.file_uploader("CSV de resultados de optimización", type="csv")
if archivo is None and os.path.exists("resultados_optimizacion.csv"):
    archivo = "resultados_optimizacion.csv"

st.title("Recomendador de escenarios de precio")
st.caption("Selección de un escenario por grupo territorio-categoría sujeta a restricciones comerciales")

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
nombres_g = [g["grupo"].iloc[0] for g in grupos]

# ----------------------------------------------------------------------------
# Barra lateral: objetivo y restricciones
# ----------------------------------------------------------------------------
_inv = {v: k for k, v in NOMBRES.items()}
objetivo = _inv[st.sidebar.selectbox("Objetivo a maximizar", list(NOMBRES.values()), index=2)]

st.sidebar.subheader("Restricción de precios")
d_all = [g["DELTA"].to_numpy() for g in grupos]
wpi_hi = sum(x.max() for x in d_all) / base["RBASE_WPI"]
wpi_max = st.sidebar.slider("WPI máximo (%)", 0.0, float(np.ceil(100 * wpi_hi)), 5.0, 0.25) / 100
usar_min = st.sidebar.checkbox("Exigir WPI mínimo")
wpi_min = (st.sidebar.slider("WPI mínimo (%)", 0.0, max(100 * wpi_max, 0.25), 0.0, 0.25) / 100
           if usar_min else None)

st.sidebar.subheader("Restricciones de indicadores")
st.sidebar.caption("Cambios mínimos permitidos frente al caso base")
restr = {"vol_min": None, "rev_min": None, "vs_min": None}
if st.sidebar.checkbox("Volume mínimo"):
    restr["vol_min"] = st.sidebar.number_input(
        "Cambio mínimo de Volume (%)", -20.0, 20.0, -2.0, 0.25,
        help="-2 significa no perder más de 2% del volumen") / 100
if st.sidebar.checkbox("Revenue mínimo"):
    restr["rev_min"] = st.sidebar.number_input(
        "Cambio mínimo de Revenue (%)", -20.0, 20.0, 0.0, 0.25,
        help="0 significa no ganar menos que el caso base") / 100
if st.sidebar.checkbox("Value Share mínimo"):
    restr["vs_min"] = st.sidebar.number_input(
        "Cambio mínimo de Value Share (pp)", -5.0, 5.0, 0.0, 0.01,
        help="0 significa no perder participación de mercado") / 100

tab1, tab_rg, tab2, tab3, tab4, tab5 = st.tabs([
    "Recomendación", "Restricciones por grupo", "Comparar objetivos", "Escenarios por grupo",
    "Sensibilidad al WPI", "Riesgo Monte Carlo"])

with tab_rg:
    st.subheader("Restricciones por grupo territorio-categoría")
    st.caption("Deja vacío lo que no quieras restringir. El WPI máximo de un grupo no puede ser "
               "menor que su WPI mínimo posible. En los grupos con mínimo de 0, poner 0 evita "
               "subir precios. En Escenario fijo escribe el número de escenario que se debe usar. "
               "Los cambios se aplican a todas las pestañas.")
    editor_base = pd.DataFrame({
        "grupo": [n.replace("|", " · ") for n in nombres_g],
        "WPI mín posible (%)": [round(100 * float((g["DELTA"] / g["RB"]).min()), 3) for g in grupos],
        "WPI máx posible (%)": [round(100 * float((g["DELTA"] / g["RB"]).max()), 3) for g in grupos],
        "escenarios": [len(g) for g in grupos],
        "WPI máx (%)": pd.Series([None] * len(grupos), dtype="float"),
        "Escenario fijo": pd.Series([None] * len(grupos), dtype="object"),
    })
    editado = st.data_editor(
        editor_base, hide_index=True, key="por_grupo", width="stretch", height=810,
        disabled=["grupo", "WPI mín posible (%)", "WPI máx posible (%)", "escenarios"],
        column_config={
            "WPI máx (%)": st.column_config.NumberColumn(min_value=0.0, step=0.1),
            "Escenario fijo": st.column_config.TextColumn(),
        })

por_grupo = []
for n, (_, fila) in zip(nombres_g, editado.iterrows()):
    w = fila["WPI máx (%)"]
    e = fila["Escenario fijo"]
    w = None if pd.isna(w) else float(w) / 100
    e = None if e is None or (isinstance(e, float) and pd.isna(e)) or str(e).strip() == "" \
        else str(e).strip()
    if w is not None or e is not None:
        por_grupo.append((n, w, e))
por_grupo = tuple(por_grupo)
restr_t = tuple(restr.items())

st.sidebar.subheader("Método")
validar = st.sidebar.checkbox("Validar con método exacto", value=True,
                              help="MILP para Revenue y Volume, Dinkelbach para Value Share")
semilla = int(st.sidebar.number_input("Semilla", value=42, step=1))

etiq = {"vol_min": "Volume mínimo", "rev_min": "Revenue mínimo", "vs_min": "Value Share mínimo"}
activas = [etiq[k] for k, v in restr.items() if v is not None] + (
    [f"{len(por_grupo)} grupos restringidos"] if por_grupo else [])
if wpi_min is not None:
    activas.append("WPI mínimo")
st.sidebar.caption("Restricciones activas: WPI máximo"
                   + (", " + ", ".join(activas) if activas else ""))

ev, vacios = construir(df, wpi_max, wpi_min, restr_t, por_grupo)
if vacios:
    st.error("Estos grupos se quedaron sin escenarios que cumplan sus restricciones: "
             + ", ".join(v.replace("|", " · ") for v in vacios)
             + ". Revisa el WPI máximo o el escenario fijo de esos grupos.")
    st.stop()
wpi_lo = sum(d.min() for d in ev.D) / base["RBASE_WPI"]
wpi_hi_f = sum(d.max() for d in ev.D) / base["RBASE_WPI"]
st.sidebar.caption(f"WPI alcanzable con estas restricciones: {100 * wpi_lo:.2f}% a "
                   f"{100 * wpi_hi_f:.2f}%")
if wpi_lo > wpi_max or (wpi_min is not None and wpi_hi_f < wpi_min):
    st.error("El problema es infactible con este rango de WPI. Ajusta los límites.")
    st.stop()

# ----------------------------------------------------------------------------
# 1. Recomendacion
# ----------------------------------------------------------------------------
with tab1:
    if activas:
        st.info("Restricciones activas: WPI máximo, " + ", ".join(activas))
    with st.spinner("Optimizando..."):
        r = resolver(df, objetivo, wpi_max, wpi_min, restr_t, por_grupo, semilla, validar)
    sol = r["final"]

    if not r["factible"]:
        st.error("No existe un portafolio que cumpla todas las restricciones al mismo tiempo. "
                 "Relaja alguna de ellas." if validar else
                 "No se encontró un portafolio que cumpla todas las restricciones. Activa la "
                 "validación con método exacto para confirmar si existe alguno, o relaja alguna.")
        st.stop()

    res = cambios(ev.indicadores(sol), base)
    st.subheader(f"Portafolio recomendado al maximizar {NOMBRES[objetivo]}")
    c = st.columns(4)
    c[0].metric("WPI", f"{res['WPI (%)']:.2f}%", f"tope {100 * wpi_max:.2f}%", delta_color="off")
    c[1].metric("Revenue vs base", f"{res['Revenue (%)']:+.3f}%")
    c[2].metric("Volume vs base", f"{res['Volume (%)']:+.3f}%")
    c[3].metric("Value Share vs base", f"{res['Value Share (pp)']:+.3f} pp")

    if validar and r["exacto"] is not None:
        clave = {"revenue": "Revenue (%)", "volume": "Volume (%)",
                 "valueshare": "Value Share (pp)"}[objetivo]
        ag = cambios(ev.indicadores(r["ag"]), base)[clave]
        ex = cambios(ev.indicadores(r["exacto"]), base)[clave]
        unidad = "pp" if objetivo == "valueshare" else "%"
        st.caption(f"Algoritmo genético: {ag:+.4f} {unidad}. Método exacto: {ex:+.4f} {unidad}. "
                   f"Se muestra la solución de: {r['metodo'].lower()}.")

    filas = []
    for g, s in zip(ev.grupos, sol):
        fila = tabla_escenarios(g).iloc[s].to_dict()
        terr, cat = g["grupo"].iloc[0].split("|")
        total = len(grupos[nombres_g.index(g["grupo"].iloc[0])])
        filas.append({"territorio": terr, "categoria": cat, **fila,
                      "escenarios permitidos": f"{len(g)} de {total}"})
    sel = pd.DataFrame(filas)
    st.markdown("**Escenario elegido en cada grupo**, con su efecto frente al caso base del grupo")
    st.dataframe(sel.round(3), hide_index=True, width="stretch")
    st.download_button("Descargar selección en CSV", sel.to_csv(index=False).encode("utf-8"),
                       f"seleccion_{objetivo}.csv", "text/csv")

    with st.expander("Convergencia del algoritmo genético"):
        st.line_chart(pd.DataFrame({"Mejor aptitud": r["hist"]}), x_label="Generación")

# ----------------------------------------------------------------------------
# 2. Comparar objetivos
# ----------------------------------------------------------------------------
with tab2:
    st.subheader("Mejor portafolio de cada objetivo con las mismas restricciones")
    filas = []
    for obj in NOMBRES:
        ro = resolver(df, obj, wpi_max, wpi_min, restr_t, por_grupo, semilla, validar)
        if ro["factible"]:
            filas.append({"Objetivo": NOMBRES[obj], **cambios(ev.indicadores(ro["final"]), base)})
    comp = pd.DataFrame(filas)
    st.dataframe(comp.round(3), hide_index=True, width="stretch")

    orden = ["Revenue", "Volume", "Value Share"]
    largo = comp.melt("Objetivo", var_name="Indicador", value_name="Cambio")
    largo = largo[largo["Indicador"] != "WPI (%)"]
    graf = alt.Chart(largo).mark_bar().encode(
        x=alt.X("Objetivo:N", title=None, sort=orden, axis=alt.Axis(labelAngle=0)),
        y=alt.Y("Cambio:Q", title="Cambio vs base"),
        color=alt.Color("Objetivo:N", legend=None, sort=orden),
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
    etiquetas = [n.replace("|", " · ") for n in nombres_g]
    k = etiquetas.index(st.selectbox("Grupo", etiquetas))
    orden_por = st.selectbox("Ordenar por", ["Revenue (%)", "Volume (%)", "Value Share (pp)",
                                             "WPI grupo (%)"])
    g_full = grupos[k]
    g_filt = ev.grupos[k]
    t = tabla_escenarios(g_full)
    t["permitido"] = np.isin(np.arange(len(t)), g_filt["pos"].to_numpy())
    t["elegido"] = np.arange(len(t)) == int(g_filt["pos"].iloc[sol[k]])
    st.dataframe(t.sort_values(orden_por, ascending=orden_por == "WPI grupo (%)").round(3),
                 hide_index=True, width="stretch", height=320)

    st.markdown("**Cada punto es un escenario.** El elegido aparece en rojo; los que quedan "
                "fuera por las restricciones del grupo aparecen tenues.")
    eje_y = st.radio("Eje vertical", ["Revenue (%)", "Volume (%)", "Value Share (pp)"],
                     horizontal=True)
    pts = alt.Chart(t).mark_circle().encode(
        x=alt.X("WPI grupo (%):Q"),
        y=alt.Y(f"{eje_y}:Q"),
        color=alt.condition("datum.elegido", alt.value("#d62728"), alt.value("#9ab")),
        size=alt.condition("datum.elegido", alt.value(220), alt.value(50)),
        opacity=alt.condition("datum.permitido", alt.value(0.9), alt.value(0.2)),
        tooltip=list(t.columns),
    ).properties(height=380)
    st.altair_chart(pts, width="stretch")
    st.caption("El escenario elegido no siempre es el mejor del grupo por sí solo, porque las "
               "restricciones se cumplen con los 22 grupos juntos.")

# ----------------------------------------------------------------------------
# 4. Sensibilidad al WPI
# ----------------------------------------------------------------------------
with tab4:
    st.subheader("Cómo cambia el resultado según el tope del WPI")
    st.caption("Se mantienen las demás restricciones activas")
    topes_txt = st.text_input("Topes de WPI a evaluar (%)", "2, 3, 4, 5")
    if st.button("Calcular sensibilidad"):
        topes = [float(x) / 100 for x in topes_txt.split(",") if x.strip()]
        filas = []
        barra = st.progress(0.0)
        for i, w in enumerate(topes):
            evw, _ = construir(df, w, wpi_min, restr_t, por_grupo)
            for obj in ["revenue", "valueshare"]:
                if wpi_lo > w:
                    continue
                rw = resolver(df, obj, w, wpi_min, restr_t, por_grupo, semilla, validar)
                if rw["factible"]:
                    filas.append({"WPI máximo (%)": 100 * w, "Objetivo": NOMBRES[obj],
                                  **cambios(evw.indicadores(rw["final"]), base)})
            barra.progress((i + 1) / len(topes))
        if filas:
            sens = pd.DataFrame(filas)
            st.dataframe(sens.round(3), hide_index=True, width="stretch")
            ind = st.radio("Indicador", ["Revenue (%)", "Volume (%)", "Value Share (pp)",
                                         "WPI (%)"], horizontal=True, key="ind_sens")
            st.altair_chart(alt.Chart(sens).mark_line(point=True).encode(
                x="WPI máximo (%):Q", y=f"{ind}:Q", color="Objetivo:N").properties(height=320),
                width="stretch")
        else:
            st.warning("Ningún tope de la lista es factible con las restricciones activas.")

# ----------------------------------------------------------------------------
# 5. Riesgo Monte Carlo
# ----------------------------------------------------------------------------
with tab5:
    st.subheader("Riesgo de los mejores portafolios bajo incertidumbre en la demanda")
    st.caption("Los portafolios se generan con las restricciones activas")
    c = st.columns(4)
    mc.SIGMA_MERCADO = c[0].number_input("σ mercado", 0.0, 1.0, 0.05, 0.01)
    mc.SIGMA_PRODUCTO = c[1].number_input("σ producto", 0.0, 1.0, 0.03, 0.01)
    mc.SIGMA_RESPUESTA = c[2].number_input("σ respuesta al precio", 0.0, 2.0, 0.30, 0.05)
    top_k = c[3].number_input("Portafolios por objetivo", 1, 10, 3)

    if st.button("Correr simulación"):
        wpi_g = {g: w for g, w, _ in por_grupo if w is not None}
        fijo = {g: e for g, _, e in por_grupo if e is not None}
        with st.spinner("Generando portafolios y simulando..."):
            with tempfile.TemporaryDirectory() as tmp:
                port, _ = op.exportar_portafolios(
                    df, wpi_max, int(top_k), semilla, os.path.join(tmp, "port.csv"),
                    wpi_min=wpi_min, restricciones=restr, wpi_grupo_max=wpi_g,
                    escenario_fijo=fijo, usar_exacto=validar)
            tabla, _, base_abs, n = mc.correr(df, port, semilla)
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
            y=alt.Y("portafolio:N", sort=None), x=f"{ind} media:Q", color="objetivo:N")
        st.altair_chart((rango + punto).properties(height=24 * len(intervalos)), width="stretch")
        st.download_button("Descargar resultados de la simulación",
                           tabla.to_csv().encode("utf-8"), "resultados_montecarlo.csv",
                           "text/csv")

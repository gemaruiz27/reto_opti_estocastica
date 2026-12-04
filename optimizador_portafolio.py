"""
Parte 3: Metodo de solucion para la seleccion de escenarios de precio
Reto Arca Continental - Optimizacion estocastica

Problema: multiple-choice knapsack (Sinha y Zoltners, 1979)
  - 22 grupos territorio-categoria, se elige exactamente un escenario por grupo
  - Restriccion global: WPI <= WPI_max (y opcionalmente >= WPI_min)
  - Objetivos alternativos: Revenue, Volume o Value Share global

Metodo:
  1. Heuristica constructiva greedy (eficiencia incremental, Sinha y Zoltners)
  2. Algoritmo genetico (metaheuristica principal), inicializado con la solucion greedy
  3. Metodo exacto para validar el AG: MILP en Revenue y Volume, Dinkelbach en Value Share

Uso:
  python optimizador_portafolio.py resultados_optimizacion.csv --wpi_max 0.05 --objetivo revenue
"""

import argparse
import time

import numpy as np
import pandas as pd

# ----------------------------------------------------------------------------
# Configuracion de columnas (ajustar si el CSV usa otros nombres)
# ----------------------------------------------------------------------------
COL_TERR = "territorio"
COL_CAT = "categoria"
COL_ESC = "escenario"
COL_ID_OPT = "id_optimizacion"
COL_PROD = "id_producto"
COL_PB = "precio_base"
COL_PS = "precio_simulado"
COL_QB = "volumen_base"
COL_QO = "volumen_opt"
COL_VSB = "value_share_base"
COL_VSO = "value_share_opt"

# Valores de productos sin optimizacion (P_0). Pendientes del socio formador.
R0, Q0, M0, RBASE0 = 0.0, 0.0, 0.0, 0.0


# ----------------------------------------------------------------------------
# 1. Preparacion de datos: un renglon por escenario (g, s)
# ----------------------------------------------------------------------------
def preparar_escenarios(df: pd.DataFrame) -> tuple[list[pd.DataFrame], dict]:
    df = df.copy()
    df["grupo"] = df[COL_TERR].astype(str) + "|" + df[COL_CAT].astype(str)
    llave_esc = [COL_ESC, COL_ID_OPT] if COL_ID_OPT in df.columns else [COL_ESC]

    df["rev"] = df[COL_PS] * df[COL_QO]
    df["delta"] = (df[COL_PS] - df[COL_PB]) * df[COL_QB]
    df["rev_base"] = df[COL_PB] * df[COL_QB]

    esc = (
        df.groupby(["grupo"] + llave_esc, sort=False)
        .agg(
            R=("rev", "sum"),
            Q=(COL_QO, "sum"),
            DELTA=("delta", "sum"),
            VS=(COL_VSO, "first"),
            RB=("rev_base", "sum"),
            QB=(COL_QB, "sum"),
            VSB=(COL_VSB, "first"),
        )
        .reset_index()
    )
    # Revenue de mercado aproximado; grupos con VS = 0 no aportan al mercado
    esc["M"] = np.where(esc["VS"] > 0, esc["R"] / esc["VS"].where(esc["VS"] > 0, 1), 0.0)
    esc["MB"] = np.where(esc["VSB"] > 0, esc["RB"] / esc["VSB"].where(esc["VSB"] > 0, 1), 0.0)

    grupos = [g.reset_index(drop=True) for _, g in esc.groupby("grupo", sort=True)]

    # Caso base: el revenue base y el volumen base son iguales en todos los escenarios de g
    base = {
        "R": R0 + sum(g["RB"].iloc[0] for g in grupos),
        "Q": Q0 + sum(g["QB"].iloc[0] for g in grupos),
        "M": M0 + sum(g["MB"].iloc[0] for g in grupos),
    }
    base["VS"] = base["R"] / base["M"] if base["M"] > 0 else np.nan
    base["RBASE_WPI"] = RBASE0 + base["R"]  # denominador del WPI
    return grupos, base


def filtrar_grupos(grupos, wpi_grupo_max=None, escenario_fijo=None):
    """Restricciones por grupo, aplicadas quitando los escenarios no permitidos.
      wpi_grupo_max: {nombre_grupo: WPI maximo del grupo en fraccion}
      escenario_fijo: {nombre_grupo: valor de la columna escenario}
    Agrega la columna pos con la posicion original del escenario en su grupo.
    Regresa la lista filtrada y la lista de grupos que quedaron sin escenarios."""
    wpi_grupo_max = wpi_grupo_max or {}
    escenario_fijo = escenario_fijo or {}
    nuevos, vacios = [], []
    for g in grupos:
        nombre = g["grupo"].iloc[0]
        g = g.assign(pos=np.arange(len(g)))
        if nombre in escenario_fijo:
            g = g[g[COL_ESC].astype(str) == str(escenario_fijo[nombre])]
        if nombre in wpi_grupo_max:
            wpi_g = np.where(g["RB"] > 0, g["DELTA"] / g["RB"].where(g["RB"] > 0, 1), 0.0)
            g = g[wpi_g <= wpi_grupo_max[nombre] + 1e-12]
        if len(g) == 0:
            vacios.append(nombre)
        nuevos.append(g.reset_index(drop=True))
    return nuevos, vacios


# ----------------------------------------------------------------------------
# 2. Evaluacion de un portafolio (vector de 22 indices, uno por grupo)
# ----------------------------------------------------------------------------
class Evaluador:
    """Restricciones globales opcionales, todas frente al caso base:
      vol_min: cambio minimo de Volume, ej. -0.02 = no perder mas de 2%
      rev_min: cambio minimo de Revenue, ej. 0.01 = ganar al menos 1%
      vs_min:  cambio minimo de Value Share en fraccion, ej. 0.0005 = +0.05 pp
    """

    def __init__(self, grupos, base, wpi_max, wpi_min=None,
                 vol_min=None, rev_min=None, vs_min=None):
        self.grupos = grupos
        self.base = base
        self.wpi_max = wpi_max
        self.wpi_min = wpi_min
        self.vol_min = vol_min
        self.rev_min = rev_min
        self.vs_min = vs_min
        # Arreglos numpy por grupo para evaluar rapido
        self.R = [g["R"].to_numpy() for g in grupos]
        self.Q = [g["Q"].to_numpy() for g in grupos]
        self.M = [g["M"].to_numpy() for g in grupos]
        self.D = [g["DELTA"].to_numpy() for g in grupos]
        self.n = [len(g) for g in grupos]

    def indicadores(self, sol):
        R = R0 + sum(self.R[g][s] for g, s in enumerate(sol))
        Q = Q0 + sum(self.Q[g][s] for g, s in enumerate(sol))
        M = M0 + sum(self.M[g][s] for g, s in enumerate(sol))
        wpi = sum(self.D[g][s] for g, s in enumerate(sol)) / self.base["RBASE_WPI"]
        vs = R / M if M > 0 else np.nan
        return {"Revenue": R, "Volume": Q, "ValueShare": vs, "WPI": wpi}

    def violacion(self, wpi):
        """Violacion solo de los limites de WPI."""
        v = max(0.0, wpi - self.wpi_max)
        if self.wpi_min is not None:
            v += max(0.0, self.wpi_min - wpi)
        return v

    def violacion_total(self, ind):
        """Violacion de todas las restricciones, en escala relativa al caso base."""
        v = self.violacion(ind["WPI"])
        if self.vol_min is not None:
            v += max(0.0, (1 + self.vol_min) - ind["Volume"] / self.base["Q"])
        if self.rev_min is not None:
            v += max(0.0, (1 + self.rev_min) - ind["Revenue"] / self.base["R"])
        if self.vs_min is not None:
            v += max(0.0, (self.base["VS"] + self.vs_min - ind["ValueShare"]) / self.base["VS"])
        return v

    def factible(self, sol):
        return self.violacion_total(self.indicadores(sol)) <= 1e-12

    def fitness(self, sol, objetivo):
        ind = self.indicadores(sol)
        clave = {"revenue": "Revenue", "volume": "Volume", "valueshare": "ValueShare"}[objetivo]
        # Se normaliza contra el caso base para que la penalizacion sea comparable
        ref = {"Revenue": self.base["R"], "Volume": self.base["Q"], "ValueShare": self.base["VS"]}[clave]
        valor = ind[clave] / ref
        penal = 1000.0 * self.violacion_total(ind)  # penalizacion fuerte por infactibilidad
        return valor - penal, ind


# ----------------------------------------------------------------------------
# 3. Heuristica greedy (eficiencia incremental tipo Sinha y Zoltners)
# ----------------------------------------------------------------------------
def greedy(ev: Evaluador, objetivo: str):
    """Parte del escenario de menor WPI en cada grupo y hace mejoras con la mejor
    razon ganancia del objetivo / consumo de WPI hasta agotar el presupuesto."""
    obj_arr = {"revenue": ev.R, "volume": ev.Q, "valueshare": ev.R}[objetivo]
    sol = [int(np.argmin(ev.D[g])) for g in range(len(ev.grupos))]
    presupuesto = ev.wpi_max * ev.base["RBASE_WPI"]
    usado = sum(ev.D[g][s] for g, s in enumerate(sol))

    while True:
        mejor, mejor_razon = None, 0.0
        for g in range(len(ev.grupos)):
            s0 = sol[g]
            ganancia = obj_arr[g] - obj_arr[g][s0]
            costo = ev.D[g] - ev.D[g][s0]
            ok = (ganancia > 0) & (usado + costo <= presupuesto)
            if not ok.any():
                continue
            razon = np.where(ok, ganancia / np.maximum(costo, 1e-9), -np.inf)
            s = int(np.argmax(razon))
            if razon[s] > mejor_razon:
                mejor, mejor_razon = (g, s), razon[s]
        if mejor is None:
            break
        g, s = mejor
        usado += ev.D[g][s] - ev.D[g][sol[g]]
        sol[g] = s
    return sol


# ----------------------------------------------------------------------------
# 4. Algoritmo genetico
# ----------------------------------------------------------------------------
def algoritmo_genetico(
    ev: Evaluador,
    objetivo: str,
    tam_pob=200,
    generaciones=500,
    p_cruza=0.9,
    p_mut=None,
    k_torneo=3,
    elite=5,
    semilla=42,
    sol_inicial=None,
    paciencia=100,
):
    rng = np.random.default_rng(semilla)
    G = len(ev.grupos)
    p_mut = p_mut if p_mut is not None else 1.0 / G

    # Poblacion inicial: aleatoria uniforme (misma distribucion de la seccion 6) + greedy
    pob = np.array([[rng.integers(ev.n[g]) for g in range(G)] for _ in range(tam_pob)])
    if sol_inicial is not None:
        pob[0] = sol_inicial

    def evaluar(p):
        return np.array([ev.fitness(ind, objetivo)[0] for ind in p])

    fit = evaluar(pob)
    historial = []
    mejor_global = fit.max()
    sin_mejora = 0

    for gen in range(generaciones):
        orden = np.argsort(-fit)
        nueva = [pob[i].copy() for i in orden[:elite]]  # elitismo

        while len(nueva) < tam_pob:
            # Seleccion por torneo
            padres = []
            for _ in range(2):
                cand = rng.integers(tam_pob, size=k_torneo)
                padres.append(pob[cand[np.argmax(fit[cand])]])
            h1, h2 = padres[0].copy(), padres[1].copy()
            # Cruza uniforme: cada gen (grupo) se hereda de uno de los padres
            if rng.random() < p_cruza:
                mascara = rng.random(G) < 0.5
                h1[mascara], h2[mascara] = padres[1][mascara], padres[0][mascara]
            # Mutacion: se cambia el escenario de un grupo por otro al azar
            for h in (h1, h2):
                for g in range(G):
                    if rng.random() < p_mut:
                        h[g] = rng.integers(ev.n[g])
                nueva.append(h)

        pob = np.array(nueva[:tam_pob])
        fit = evaluar(pob)
        historial.append(fit.max())

        if fit.max() > mejor_global + 1e-12:
            mejor_global, sin_mejora = fit.max(), 0
        else:
            sin_mejora += 1
        if sin_mejora >= paciencia:
            break

    orden = np.argsort(-fit)
    mejor = pob[orden[0]]
    algoritmo_genetico.poblacion_final = pob[orden]  # ordenada de mejor a peor
    return list(mejor), historial


def busqueda_local(ev: Evaluador, objetivo: str, sol, max_pasadas=50):
    """Mejora 1-opt: para cada grupo prueba todos sus escenarios dejando fijos los
    demas y aplica el mejor cambio. Repite hasta que ningun cambio mejora."""
    sol = list(sol)
    clave = {"revenue": "Revenue", "volume": "Volume", "valueshare": "ValueShare"}[objetivo]
    b = ev.base
    ref = {"Revenue": b["R"], "Volume": b["Q"], "ValueShare": b["VS"]}[clave]

    def fit_vec(R, Q, M, D):
        wpi = D / b["RBASE_WPI"]
        with np.errstate(divide="ignore", invalid="ignore"):
            vs = np.where(M > 0, R / M, np.nan)
        val = {"Revenue": R, "Volume": Q, "ValueShare": vs}[clave] / ref
        v = np.maximum(0, wpi - ev.wpi_max)
        if ev.wpi_min is not None:
            v += np.maximum(0, ev.wpi_min - wpi)
        if ev.vol_min is not None:
            v += np.maximum(0, (1 + ev.vol_min) - Q / b["Q"])
        if ev.rev_min is not None:
            v += np.maximum(0, (1 + ev.rev_min) - R / b["R"])
        if ev.vs_min is not None:
            v += np.maximum(0, (b["VS"] + ev.vs_min - vs) / b["VS"])
        return np.nan_to_num(val - 1000.0 * v, nan=-np.inf)

    for _ in range(max_pasadas):
        R = R0 + sum(ev.R[g][s] for g, s in enumerate(sol))
        Q = Q0 + sum(ev.Q[g][s] for g, s in enumerate(sol))
        M = M0 + sum(ev.M[g][s] for g, s in enumerate(sol))
        D = sum(ev.D[g][s] for g, s in enumerate(sol))
        actual = fit_vec(np.array([R]), np.array([Q]), np.array([M]), np.array([D]))[0]
        mejor = (0.0, None, None)
        for g in range(len(sol)):
            s0 = sol[g]
            f = fit_vec(R - ev.R[g][s0] + ev.R[g], Q - ev.Q[g][s0] + ev.Q[g],
                        M - ev.M[g][s0] + ev.M[g], D - ev.D[g][s0] + ev.D[g])
            k = int(np.argmax(f))
            if f[k] - actual > mejor[0] + 1e-12:
                mejor = (f[k] - actual, g, k)
        if mejor[1] is None:
            break
        sol[mejor[1]] = mejor[2]
    return sol


def resolver(ev: Evaluador, objetivo: str, semilla=42):
    """Metodo completo: greedy -> algoritmo genetico -> busqueda local."""
    s_g = greedy(ev, objetivo)
    s_ag, hist = algoritmo_genetico(ev, objetivo, semilla=semilla, sol_inicial=s_g)
    s_bl = busqueda_local(ev, objetivo, s_ag)
    if ev.fitness(s_bl, objetivo)[0] >= ev.fitness(s_ag, objetivo)[0]:
        s_ag = s_bl
    return s_g, s_ag, hist


# ----------------------------------------------------------------------------
# 5. Referencia exacta: MILP para Revenue y Volume, Dinkelbach para Value Share
# ----------------------------------------------------------------------------
def _milp_lineal(ev: Evaluador, coef):
    """Maximiza sum coef[g][s] x[g,s] con todas las restricciones del Evaluador."""
    from scipy.optimize import milp, LinearConstraint, Bounds
    from scipy.sparse import lil_matrix

    G = len(ev.grupos)
    offs = np.cumsum([0] + ev.n)
    N = offs[-1]
    c = -np.concatenate(coef)  # milp minimiza
    d = np.concatenate(ev.D)

    A = lil_matrix((G, N))
    for g in range(G):
        A[g, offs[g]:offs[g + 1]] = 1
    restr = [LinearConstraint(A.tocsr(), 1, 1)]  # un escenario por grupo
    lo = -np.inf if ev.wpi_min is None else ev.wpi_min * ev.base["RBASE_WPI"]
    restr.append(LinearConstraint(d.reshape(1, -1), lo, ev.wpi_max * ev.base["RBASE_WPI"]))
    b = ev.base
    if ev.vol_min is not None:
        restr.append(LinearConstraint(np.concatenate(ev.Q).reshape(1, -1),
                                      (1 + ev.vol_min) * b["Q"] - Q0, np.inf))
    if ev.rev_min is not None:
        restr.append(LinearConstraint(np.concatenate(ev.R).reshape(1, -1),
                                      (1 + ev.rev_min) * b["R"] - R0, np.inf))
    if ev.vs_min is not None:
        # R / M >= v  es lineal:  sum (R - v M) x >= -(R0 - v M0)
        v = b["VS"] + ev.vs_min
        coef_vs = np.concatenate(ev.R) - v * np.concatenate(ev.M)
        restr.append(LinearConstraint(coef_vs.reshape(1, -1), -(R0 - v * M0), np.inf))

    res = milp(c, constraints=restr, integrality=np.ones(N), bounds=Bounds(0, 1),
               options={"mip_rel_gap": 1e-9})
    if not res.success:
        return None
    x = res.x.round().astype(int)
    return [int(np.argmax(x[offs[g]:offs[g + 1]])) for g in range(G)]


def milp_exacto(ev: Evaluador, objetivo: str, max_iter=30):
    """Solucion exacta con scipy.optimize.milp (solver HiGHS).
    Revenue y Volume: un solo MILP.
    Value Share: metodo de Dinkelbach para programacion fraccional. Se resuelve
    max (R - lam M) y se actualiza lam = R/M hasta que el optimo es cero."""
    if objetivo in ("revenue", "volume"):
        return _milp_lineal(ev, ev.R if objetivo == "revenue" else ev.Q)

    sol = _milp_lineal(ev, ev.R)  # punto de partida factible
    if sol is None:
        return None
    for _ in range(max_iter):
        ind = ev.indicadores(sol)
        lam = ind["ValueShare"]
        coef = [ev.R[g] - lam * ev.M[g] for g in range(len(ev.grupos))]
        nueva = _milp_lineal(ev, coef)
        if nueva is None:
            break
        f = (R0 + sum(ev.R[g][s] for g, s in enumerate(nueva))) - lam * (
            M0 + sum(ev.M[g][s] for g, s in enumerate(nueva)))
        sol = nueva
        if f <= 1e-9 * ev.base["R"]:
            break
    return sol


# ----------------------------------------------------------------------------
# 6. Reporte
# ----------------------------------------------------------------------------
def resumen(nombre, ind, base, segundos):
    return {
        "Metodo": nombre,
        "WPI (%)": round(100 * ind["WPI"], 3),
        "dRevenue (%)": round(100 * (ind["Revenue"] / base["R"] - 1), 3),
        "dVolume (%)": round(100 * (ind["Volume"] / base["Q"] - 1), 3),
        "dValueShare (pp)": round(100 * (ind["ValueShare"] - base["VS"]), 4),
        "Tiempo (s)": round(segundos, 2),
    }


def correr(df, objetivo="revenue", wpi_max=0.05, wpi_min=None, semilla=42, restricciones=None):
    grupos, base = preparar_escenarios(df)
    ev = Evaluador(grupos, base, wpi_max, wpi_min, **(restricciones or {}))
    filas = []

    # Chequeo de factibilidad: rango de WPI alcanzable
    wpi_lo = sum(d.min() for d in ev.D) / base["RBASE_WPI"]
    wpi_hi = sum(d.max() for d in ev.D) / base["RBASE_WPI"]
    print(f"WPI alcanzable: [{100*wpi_lo:.3f}%, {100*wpi_hi:.3f}%]")
    if wpi_lo > wpi_max or (wpi_min is not None and wpi_hi < wpi_min):
        print("El problema es infactible con este rango de WPI.")
        return None, None, None

    t = time.time(); s_g = greedy(ev, objetivo)
    filas.append(resumen("Greedy", ev.indicadores(s_g), base, time.time() - t))

    t = time.time(); _, s_ag, hist = resolver(ev, objetivo, semilla)
    filas.append(resumen("Algoritmo genetico", ev.indicadores(s_ag), base, time.time() - t))
    if not ev.factible(s_ag):
        print("Aviso: el algoritmo genetico no encontro una solucion que cumpla todas las restricciones.")

    t = time.time(); s_ex = milp_exacto(ev, objetivo)
    if s_ex is not None:
        filas.append(resumen("MILP exacto", ev.indicadores(s_ex), base, time.time() - t))

    tabla = pd.DataFrame(filas)
    seleccion = pd.DataFrame({
        "grupo": [g["grupo"].iloc[0] for g in grupos],
        "escenario": [g[COL_ESC].iloc[s] for g, s in zip(grupos, s_ag)],
    })
    return tabla, seleccion, hist


# ----------------------------------------------------------------------------
# 7. Exportar portafolios para la simulacion Monte Carlo
# ----------------------------------------------------------------------------
def exportar_portafolios(df, wpi_max=0.05, top_k=10, semilla=42,
                         salida="portafolios_montecarlo.csv", wpi_min=None,
                         restricciones=None, wpi_grupo_max=None, escenario_fijo=None,
                         usar_exacto=True):
    """Genera un CSV en formato largo: un renglon por portafolio y grupo, con el
    escenario e id_optimizacion elegidos. Incluye el caso base (escenario sin
    cambio no existe en todos los grupos, asi que el caso base se marca con
    escenario = BASE y se simula con precio_base y volumen_base)."""
    grupos, base = preparar_escenarios(df)
    grupos, _ = filtrar_grupos(grupos, wpi_grupo_max, escenario_fijo)
    ev = Evaluador(grupos, base, wpi_max, wpi_min, **(restricciones or {}))
    tiene_id = COL_ID_OPT in grupos[0].columns
    filas, resumen_port = [], []

    def agregar(nombre, objetivo, sol):
        ind = ev.indicadores(sol)
        resumen_port.append({"portafolio": nombre, "objetivo": objetivo,
                             "factible": ev.factible(sol),
                             **resumen(nombre, ind, base, 0)})
        for g, s in zip(grupos, sol):
            terr, cat = g["grupo"].iloc[0].split("|")
            filas.append({"portafolio": nombre, "objetivo": objetivo,
                          COL_TERR: terr, COL_CAT: cat,
                          COL_ESC: g[COL_ESC].iloc[s],
                          COL_ID_OPT: g[COL_ID_OPT].iloc[s] if tiene_id else None})

    for obj in ["revenue", "volume", "valueshare"]:
        s_g = greedy(ev, obj)
        algoritmo_genetico(ev, obj, semilla=semilla, sol_inicial=s_g)
        pob = algoritmo_genetico.poblacion_final
        candidatos = [busqueda_local(ev, obj, pob[0])] + [list(x) for x in pob]
        if usar_exacto:
            s_ex = milp_exacto(ev, obj)
            if s_ex is not None and ev.fitness(s_ex, obj)[0] > ev.fitness(candidatos[0], obj)[0]:
                candidatos.insert(0, s_ex)
        vistos, k = set(), 0
        for ind in candidatos:
            t = tuple(int(v) for v in ind)
            if t in vistos or not ev.factible(t):
                continue
            vistos.add(t)
            k += 1
            agregar(f"{obj}_{k:02d}", obj, t)
            if k == top_k:
                break

    port = pd.DataFrame(filas)
    base_rows = pd.DataFrame({"portafolio": "base", "objetivo": "base",
                              COL_TERR: [g["grupo"].iloc[0].split("|")[0] for g in grupos],
                              COL_CAT: [g["grupo"].iloc[0].split("|")[1] for g in grupos],
                              COL_ESC: "BASE", COL_ID_OPT: None})
    port = pd.concat([base_rows, port], ignore_index=True)
    port.to_csv(salida, index=False)
    res = pd.DataFrame(resumen_port).drop(columns=["Metodo", "Tiempo (s)"])
    res.to_csv(salida.replace(".csv", "_resumen.csv"), index=False)
    print(f"Guardado {salida} ({port['portafolio'].nunique()} portafolios) y su resumen")
    return port, res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("csv")
    ap.add_argument("--objetivo", default="revenue", choices=["revenue", "volume", "valueshare"])
    ap.add_argument("--wpi_max", type=float, default=0.05)
    ap.add_argument("--wpi_min", type=float, default=None)
    ap.add_argument("--semilla", type=int, default=42)
    ap.add_argument("--vol_min", type=float, default=None,
                    help="Cambio minimo de Volume vs base, ej. -0.02")
    ap.add_argument("--rev_min", type=float, default=None,
                    help="Cambio minimo de Revenue vs base, ej. 0.01")
    ap.add_argument("--vs_min", type=float, default=None,
                    help="Cambio minimo de Value Share vs base en fraccion, ej. 0.0005 = +0.05 pp")
    ap.add_argument("--exportar", action="store_true",
                    help="Guarda los mejores portafolios de los 3 objetivos para Monte Carlo")
    ap.add_argument("--top_k", type=int, default=10)
    a = ap.parse_args()

    df = pd.read_csv(a.csv)
    restr = {"vol_min": a.vol_min, "rev_min": a.rev_min, "vs_min": a.vs_min}
    if a.exportar:
        exportar_portafolios(df, a.wpi_max, a.top_k, a.semilla, wpi_min=a.wpi_min,
                             restricciones=restr)
        raise SystemExit(0)
    tabla, seleccion, _ = correr(df, a.objetivo, a.wpi_max, a.wpi_min, a.semilla, restr)
    if tabla is None:
        raise SystemExit(1)
    print(tabla.to_string(index=False))
    print("\nEscenario elegido por grupo (AG):")
    print(seleccion.to_string(index=False))

"""
Parte 4: Simulacion Monte Carlo de los portafolios candidatos
Reto Arca Continental - Optimizacion estocastica

Entrada:
  - CSV de resultados de optimizacion (un renglon por producto y escenario)
  - portafolios_montecarlo.csv generado con optimizador_portafolio.py --exportar

Modelo de incertidumbre de la demanda, para cada corrida r, grupo g y producto i:
  q_i = q_i^base * A_g * E_i  +  (q_i^opt - q_i^base) * B_g

  A_g ~ Lognormal, media 1, sigma = SIGMA_MERCADO   choque comun del mercado del grupo
  E_i ~ Lognormal, media 1, sigma = SIGMA_PRODUCTO  ruido propio de cada producto
  B_g ~ Normal(1, SIGMA_RESPUESTA), truncada en 0   error en la respuesta al precio

El revenue de mercado del grupo se mueve con el mismo choque A_g:
  M_g = (R_g^opt / VS_g^opt) * A_g

Se usan numeros aleatorios comunes: todos los portafolios, incluido el caso base,
se evaluan con las mismas realizaciones, asi las diferencias reflejan la decision
de precios y no el azar.

Uso:
  python montecarlo_portafolios.py resultados_optimizacion.csv portafolios_montecarlo.csv
"""

import argparse

import numpy as np
import pandas as pd

from optimizador_portafolio import (COL_CAT, COL_ESC, COL_ID_OPT, COL_PB, COL_PROD,
                                    COL_PS, COL_QB, COL_QO, COL_TERR, COL_VSB, COL_VSO)

# ----------------------------------------------------------------------------
# Supuestos de incertidumbre (ajustables, se reportan en el documento)
# ----------------------------------------------------------------------------
SIGMA_MERCADO = 0.05     # 5% de variacion del mercado de cada grupo
SIGMA_PRODUCTO = 0.03    # 3% de variacion propia de cada producto
SIGMA_RESPUESTA = 0.30   # 30% de error en el cambio de volumen que predice el escenario

# Tolerancias para el margen de error del IC 95% de la media
TOLERANCIA = {"dRevenue (%)": 0.02, "dVolume (%)": 0.02, "dValueShare (pp)": 0.005}
N_PILOTO = 1000
N_MAX = 50000


# ----------------------------------------------------------------------------
# 1. Construir arreglos por portafolio
# ----------------------------------------------------------------------------
def preparar(df, port):
    df = df.copy()
    df["grupo"] = df[COL_TERR].astype(str) + "|" + df[COL_CAT].astype(str)
    grupos = sorted(df["grupo"].unique())
    gidx = {g: k for k, g in enumerate(grupos)}

    # Catalogo fijo de productos por grupo (mismo orden en todos los portafolios)
    primer = df.groupby("grupo")[[COL_ESC, COL_ID_OPT]].first().reset_index()
    cat = df.merge(primer, on=["grupo", COL_ESC, COL_ID_OPT])
    cat = cat.sort_values(["grupo", COL_PROD]).reset_index(drop=True)
    cat["g"] = cat["grupo"].map(gidx)
    prod_key = cat[["grupo", COL_PROD]]

    datos = {}
    for nombre, sub in port.groupby("portafolio", sort=False):
        if (sub[COL_ESC].astype(str) == "BASE").all():
            p = cat[COL_PB].to_numpy()
            qo = cat[COL_QB].to_numpy()
            vs = cat.groupby("g")[COL_VSB].first().reindex(range(len(grupos))).to_numpy()
        else:
            sub = sub.copy()
            sub["grupo"] = sub[COL_TERR].astype(str) + "|" + sub[COL_CAT].astype(str)
            sub[COL_ESC] = sub[COL_ESC].astype(df[COL_ESC].dtype)
            if COL_ID_OPT in sub and sub[COL_ID_OPT].notna().all():
                sub[COL_ID_OPT] = sub[COL_ID_OPT].astype(df[COL_ID_OPT].dtype)
                llaves = ["grupo", COL_ESC, COL_ID_OPT]
            else:
                llaves = ["grupo", COL_ESC]
            filas = df.merge(sub[llaves], on=llaves)
            filas = prod_key.merge(filas, on=["grupo", COL_PROD], how="left")
            if filas[COL_PS].isna().any():
                raise ValueError(f"El portafolio {nombre} no se pudo unir con todos los productos")
            p = filas[COL_PS].to_numpy()
            qo = filas[COL_QO].to_numpy()
            vs = filas.assign(g=filas["grupo"].map(gidx)).groupby("g")[COL_VSO].first() \
                      .reindex(range(len(grupos))).to_numpy()
        datos[nombre] = {"p": p, "qo": qo, "vs": vs}

    base_arr = {"qb": cat[COL_QB].to_numpy(), "g": cat["g"].to_numpy(), "G": len(grupos)}
    return datos, base_arr, port.groupby("portafolio", sort=False)["objetivo"].first()


# ----------------------------------------------------------------------------
# 2. Simulacion
# ----------------------------------------------------------------------------
def lognormal_media1(rng, sigma, size):
    return rng.lognormal(-sigma ** 2 / 2, sigma, size)


def simular(datos, b, n, semilla):
    rng = np.random.default_rng(semilla)
    G, g, qb = b["G"], b["g"], b["qb"]
    A = lognormal_media1(rng, SIGMA_MERCADO, (n, G))
    E = lognormal_media1(rng, SIGMA_PRODUCTO, (n, len(qb)))
    B = np.clip(rng.normal(1, SIGMA_RESPUESTA, (n, G)), 0, None)

    out = {}
    for nombre, d in datos.items():
        q = qb * A[:, g] * E + (d["qo"] - qb) * B[:, g]
        q = np.clip(q, 0, None)
        rev_prod = d["p"] * q
        R_g = np.zeros((n, G))
        np.add.at(R_g.T, g, rev_prod.T)  # revenue simulado por grupo
        # Revenue de mercado: deterministico del escenario por el choque comun A_g
        R_det_g = np.bincount(g, weights=d["p"] * d["qo"], minlength=G)
        with np.errstate(divide="ignore", invalid="ignore"):
            M_det_g = np.where(d["vs"] > 0, R_det_g / d["vs"], 0.0)
        M_g = M_det_g * A
        valido = d["vs"] > 0
        out[nombre] = {
            "R": R_g.sum(1),
            "Q": q.sum(1),
            "VS": R_g[:, valido].sum(1) / M_g[:, valido].sum(1),
        }
    return out


def metricas(sim, base="base"):
    b = sim[base]
    filas = {}
    for nombre, s in sim.items():
        filas[nombre] = pd.DataFrame({
            "dRevenue (%)": 100 * (s["R"] / b["R"] - 1),
            "dVolume (%)": 100 * (s["Q"] / b["Q"] - 1),
            "dValueShare (pp)": 100 * (s["VS"] - b["VS"]),
        })
    return filas


def resumen_portafolio(d):
    n = len(d)
    r = {}
    for col in d.columns:
        x = d[col]
        hw = 1.96 * x.std(ddof=1) / np.sqrt(n)
        r[f"{col} media"] = x.mean()
        r[f"{col} IC95 +/-"] = hw
        r[f"{col} P5"] = x.quantile(0.05)
        r[f"{col} P95"] = x.quantile(0.95)
    r["P(Revenue > base)"] = (d["dRevenue (%)"] > 0).mean()
    r["P(Volume < -2%)"] = (d["dVolume (%)"] < -2).mean()
    r["P(Value Share > base)"] = (d["dValueShare (pp)"] > 0).mean()
    return r


# ----------------------------------------------------------------------------
# 3. Numero de corridas (seccion 10.4: piloto + IC 95%)
# ----------------------------------------------------------------------------
def corridas_necesarias(met):
    n_req = 0
    for d in met.values():
        for col, tol in TOLERANCIA.items():
            s = d[col].std(ddof=1)
            n_req = max(n_req, int(np.ceil((1.96 * s / tol) ** 2)))
    return n_req


def correr(df, port, semilla=42):
    datos, b, objetivos = preparar(df, port)

    sim = simular(datos, b, N_PILOTO, semilla)
    met = metricas(sim)
    n_req = corridas_necesarias(met)
    n_final = int(min(max(int(1.1 * n_req), N_PILOTO), N_MAX))  # 10% de margen
    print(f"Corridas piloto: {N_PILOTO}. Corridas necesarias para la tolerancia: {n_req}."
          f" Corridas finales: {n_final}")
    if n_final > N_PILOTO:
        sim = simular(datos, b, n_final, semilla + 1)
        met = metricas(sim)

    tabla = pd.DataFrame({k: resumen_portafolio(v) for k, v in met.items()}).T
    tabla.insert(0, "objetivo", objetivos.reindex(tabla.index))
    tabla.loc["base", [c for c in tabla.columns if c.startswith("P(")]] = np.nan
    base_abs = {"Revenue base": sim["base"]["R"].mean(), "Volume base": sim["base"]["Q"].mean(),
                "Value Share base": sim["base"]["VS"].mean()}
    return tabla, met, base_abs, n_final


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("csv_resultados")
    ap.add_argument("csv_portafolios")
    ap.add_argument("--semilla", type=int, default=42)
    ap.add_argument("--salida", default="resultados_montecarlo.csv")
    ap.add_argument("--sigma_mercado", type=float, default=SIGMA_MERCADO)
    ap.add_argument("--sigma_producto", type=float, default=SIGMA_PRODUCTO)
    ap.add_argument("--sigma_respuesta", type=float, default=SIGMA_RESPUESTA)
    a = ap.parse_args()
    SIGMA_MERCADO, SIGMA_PRODUCTO, SIGMA_RESPUESTA = a.sigma_mercado, a.sigma_producto, a.sigma_respuesta
    print(f"Supuestos: sigma_mercado={SIGMA_MERCADO}, sigma_producto={SIGMA_PRODUCTO},"
          f" sigma_respuesta={SIGMA_RESPUESTA}")

    df = pd.read_csv(a.csv_resultados)
    port = pd.read_csv(a.csv_portafolios)
    tabla, met, base_abs, n = correr(df, port, a.semilla)

    tabla.to_csv(a.salida)
    print("\nCaso base simulado (media):")
    for k, v in base_abs.items():
        print(f"  {k}: {v:,.4f}")

    cols = ["objetivo", "dRevenue (%) media", "dVolume (%) media", "dValueShare (pp) media",
            "P(Revenue > base)", "P(Volume < -2%)", "P(Value Share > base)"]
    lideres = tabla[tabla.index.str.endswith("_01") | (tabla.index == "base")]
    pd.set_option("display.width", 200)
    print("\nMejor portafolio de cada objetivo:")
    print(lideres[cols].round(4).to_string())
    print(f"\nTabla completa de {len(tabla)} portafolios guardada en {a.salida}")

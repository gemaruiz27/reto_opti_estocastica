# Optimización de precios a nivel portafolio: Arca Continental

Reto de Optimización estocástica, Tecnológico de Monterrey, Campus Monterrey.

El proyecto elige un escenario de precios por cada grupo territorio-categoría para armar una recomendación nacional, sujeta a un tope global de incremento ponderado de precios (WPI). Después evalúa los portafolios candidatos con una simulación Monte Carlo.

## Archivos

| Archivo | Descripción |
|---|---|
| `optimizador_portafolio.py` | Resuelve el problema de selección de escenarios, un multiple-choice knapsack, con una heurística greedy, un algoritmo genético con búsqueda local y un método exacto de validación: MILP para Revenue y Volume, y el método de Dinkelbach para Value Share. Acepta restricciones de WPI, de cambios mínimos en los indicadores y por grupo. También exporta los portafolios candidatos para la simulación. |
| `montecarlo_portafolios.py` | Simula la demanda de cada portafolio candidato y reporta valor esperado, intervalos de confianza y probabilidades de riesgo frente al caso base. |
| `app.py` | Interfaz en Streamlit para elegir objetivo y tope de WPI, ver el escenario recomendado en cada grupo, comparar objetivos, analizar sensibilidad y correr la simulación Monte Carlo. |
| `diagrama_conceptual.png` | Diagrama del flujo completo del proyecto. |

## Instalación

```
pip install -r requirements.txt
```

## Datos

Los scripts usan el CSV de resultados de optimización del socio formador, con un renglón por producto y escenario y estas columnas:

`id_producto, categoria, escenario, territorio, id_optimizacion, precio_base, precio_simulado, volumen_base, volumen_opt, value_share_base, value_share_opt`

Los datos no se incluyen en el repositorio. Coloca el archivo en la misma carpeta que los scripts.

## Uso

**1. Optimizar un objetivo**, que puede ser `revenue`, `volume` o `valueshare`:

```
python optimizador_portafolio.py resultados_optimizacion.csv --objetivo revenue --wpi_max 0.05
```

Restricciones opcionales: `--wpi_min`, `--vol_min -0.02` para no perder más de 2% de volumen, `--rev_min 0.01` para ganar al menos 1% de revenue y `--vs_min 0.0005` para ganar al menos 0.05 pp de Value Share.

Muestra el resultado del greedy, del algoritmo genético y del MILP exacto, que solo aplica para Revenue y Volume, y el escenario elegido en cada grupo.

**2. Exportar los portafolios candidatos:**

```
python optimizador_portafolio.py resultados_optimizacion.csv --exportar --wpi_max 0.05
```

Genera `portafolios_montecarlo.csv` con el caso base y los 10 mejores portafolios factibles de cada objetivo, y `portafolios_montecarlo_resumen.csv` con sus indicadores deterministas.

**3. Simular con Monte Carlo:**

```
python montecarlo_portafolios.py resultados_optimizacion.csv portafolios_montecarlo.csv
```

Genera `resultados_montecarlo.csv`. Para el análisis de sensibilidad se pueden cambiar los supuestos de incertidumbre:

```
python montecarlo_portafolios.py resultados_optimizacion.csv portafolios_montecarlo.csv --sigma_respuesta 0.6 --salida mc_sensibilidad.csv
```

## Interfaz

```
streamlit run app.py
```

Se abre en el navegador. Si `resultados_optimizacion.csv` está en la carpeta se carga solo; si no, se sube desde la barra lateral. En la barra lateral se eligen el objetivo y las restricciones globales: WPI máximo y mínimo, y cambios mínimos permitidos de Volume, Revenue y Value Share frente al caso base. Todas las pestañas usan las mismas restricciones.

La interfaz tiene seis pestañas:

- **Recomendación:** portafolio óptimo para el objetivo y las restricciones elegidas, con el escenario de cada grupo y opción de descargarlo. Con la validación activa, compara el algoritmo genético contra el método exacto y muestra la mejor solución.
- **Restricciones por grupo:** WPI máximo de cada grupo territorio-categoría y opción de fijar un escenario.
- **Comparar objetivos:** mejor portafolio de Revenue, Volume y Value Share lado a lado.
- **Escenarios por grupo:** ranking de todos los escenarios de un grupo, con el elegido resaltado.
- **Sensibilidad al WPI:** resultados con distintos topes.
- **Riesgo Monte Carlo:** valor esperado y probabilidades de riesgo de los mejores portafolios.

## Supuestos pendientes

- Los productos sin optimización no están en los datos, así que sus valores están en cero dentro de `optimizador_portafolio.py`. Los indicadores se calculan solo con los 22 grupos optimizados.
- Los parámetros de incertidumbre de la simulación son supuestos del equipo y deben confirmarse con el socio formador.
- La semilla por defecto es 42 para que los resultados sean reproducibles.

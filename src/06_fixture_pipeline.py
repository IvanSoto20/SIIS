"""
06 - FIXTURE PARA VERIFICAR EL PIPELINE DE LA APP (datos propios)

La app web recibe los datos crudos de una empresa y los pasa por la MISMA secuencia que los datos del dataset:
limpieza (02_limpieza_2024) -> ratios (03_ratios_2024) -> ratios del modelo (04_modelo) -> LightGBM.
En produccion (Vercel) esa secuencia corre en JavaScript (app/server/pipeline.js), porque alli no hay Python.

Este script genera la evidencia de que ambas implementaciones coinciden: toma empresas reales, reconstruye su
ingreso CRUDO (df_maestro_crudo_2024.pkl) y guarda lo que los scripts de verdad produjeron:
    - el dataset limpio (df_maestro_limpio_2024.pkl, salida de 02)
    - las 48 variables finales (dashboard de 04_modelo.py)
    - la probabilidad del modelo final (prob_modelo)

Salidas:
    app/server/data/constantes.json              mediana de edad que usa 02 para fechas invalidas
    app/server/test/golden_pipeline.json.gz      casos para app/server/test/pipeline.test.js

Uso (desde la raiz del repo):
    .venv/bin/python src/06_fixture_pipeline.py
"""
import contextlib
import gzip
import json
import os
import runpy

import numpy as np
import pandas as pd

RAIZ = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
CAMPOS = json.load(open(os.path.join(RAIZ, "app", "shared", "campos.json"), encoding="utf-8"))["campos"]

F_CONST = "Fecha de constitución (Aaaa-Mm-Dd)"
F_CORTE = "Fecha de Corte"
C_REVISOR = "Concepto del Revisor fiscal en su informe"
C_REEXP = "Estos estados financieros presentan información reexpresada?"
C_DISTRIB = "El Máximo Órgano Social aprobó distribuir utilidades del ejercicio inmediatamente anterior"

crudo = pd.read_pickle(os.path.join(RAIZ, "data", "interim", "df_maestro_crudo_2024.pkl"))
limpio = pd.read_pickle(os.path.join(RAIZ, "data", "interim", "df_maestro_limpio_2024.pkl"))

# ------------------------------------------------------------------------------
# 1. Mediana de edad que usa 02_limpieza_2024.py (se calcula sobre todo el crudo, antes de imputar)
# ------------------------------------------------------------------------------
correcciones = {r"^119": "199", r"^020": "200", r"^021": "201", r"^0189": "1989", r"^0199": "1999",
                r"^0997": "1997", r"^0015": "2015", r"^0986": "1986"}
fechas = crudo[F_CONST].astype(str).str.strip()
for patron, reemplazo in correcciones.items():
    fechas = fechas.str.replace(patron, reemplazo, regex=True)
fechas = pd.to_datetime(fechas, errors="coerce")
fechas = fechas.where((fechas.dt.year >= 1900) & (fechas.dt.year <= 2025))
edad = (pd.to_datetime(crudo[F_CORTE], errors="coerce") - fechas).dt.days / 365.25
mediana_edad = float(edad.median())
# contraste: la edad que dejo el script real en las empresas sin fecha valida debe ser esa mediana
sin_fecha = fechas.isna().values
edad_real = limpio.set_index("NIT")["Edad_Empresa_Anios"].reindex(crudo.loc[sin_fecha, "NIT"]).dropna()
assert np.allclose(edad_real.values, mediana_edad), "la mediana de edad no coincide con la del script 02"
with open(os.path.join(RAIZ, "app", "server", "data", "constantes.json"), "w") as f:
    json.dump({"mediana_edad": mediana_edad}, f)
print(f"mediana_edad = {mediana_edad:.6f} ({int(sin_fecha.sum())} empresas sin fecha valida)")

# ------------------------------------------------------------------------------
# 2. Salidas reales de 04_modelo.py (variables finales del panel) y del modelo final
# ------------------------------------------------------------------------------
print("Ejecutando 04_modelo.py ...")
with open(os.devnull, "w") as nulo, contextlib.redirect_stdout(nulo):
    fd_err = os.dup(2)
    os.dup2(nulo.fileno(), 2)
    try:
        g = runpy.run_path(os.path.join(RAIZ, "src", "04_modelo.py"))
    finally:
        os.dup2(fd_err, 2)
dashboard: pd.DataFrame = g["dashboard"]
cols_desc = ["Razon_Social", "CIIU", "Estado_Actual", "Punto_Entrada", "Concepto_Revisor_Fiscal",
             "Estados_Reexpresados", "Distribuyo_Utilidades"]
FEATURES = [c for c in dashboard.columns if c not in ["NIT", *cols_desc]]

probs = json.load(open(os.path.join(RAIZ, "app", "server", "test", "referencia_probs.json")))
assert len(probs) == len(dashboard)
prob_por_nit = dict(zip(dashboard["NIT"], probs))

# ------------------------------------------------------------------------------
# 3. Seleccion de casos: todos los que el script 02 modifico de forma no trivial + una muestra al azar
# ------------------------------------------------------------------------------
cr = crudo.set_index("NIT")
li = limpio.set_index("NIT")
panel = dashboard["NIT"].tolist()
cols_num = [c["columna"] for c in CAMPOS]

def modificados(nit):
    """True si la limpieza cambio un valor que venia informado (no solo relleno de nulos)."""
    a, b = cr.loc[nit, cols_num], li.loc[nit, [c for c in cols_num if c in li.columns]]
    for c in b.index:
        v0, v1 = a[c], b[c]
        if pd.notna(v0) and not np.isclose(float(v0), float(v1), rtol=1e-12, atol=1e-9):
            return True
    return False

especiales = [n for n in panel if modificados(n) or pd.isna(cr.loc[n, F_CONST])]
rng = np.random.default_rng(7)
azar = [n for n in rng.choice(panel, 2500, replace=False).tolist() if n not in set(especiales)]
elegidos = especiales + azar
print(f"casos: {len(especiales)} con ajustes de limpieza + {len(azar)} al azar")

def num(v):
    return None if pd.isna(v) else float(v)

def txt(v):
    return None if pd.isna(v) else str(v)

fila_feat = dashboard.set_index("NIT")
casos = []
for nit in elegidos:
    r = cr.loc[nit]
    l = li.loc[nit]
    casos.append({
        "nit": nit,
        "entrada": {
            "valores": {c["id"]: num(r[c["columna"]]) for c in CAMPOS},
            "fecha_constitucion": txt(r[F_CONST]),
            "fecha_corte": txt(r[F_CORTE]),
            "revisor": txt(r[C_REVISOR]),
            "reexpresados": txt(r[C_REEXP]),
            "distribuyo_utilidades": txt(r[C_DISTRIB]),
        },
        "limpio": {
            "valores": {c["id"]: num(l[c["columna"]]) for c in CAMPOS if c["columna"] in li.columns},
            "edad": float(l["Edad_Empresa_Anios"]),
            "revisor": str(l[C_REVISOR]),
            "reexpresados": str(l[C_REEXP]),
            "distribuyo_utilidades": str(l[C_DISTRIB]),
        },
        "features": {c: float(fila_feat.loc[nit, c]) for c in FEATURES},
        "probabilidad": float(prob_por_nit[nit]),
    })

out = os.path.join(RAIZ, "app", "server", "test", "golden_pipeline.json.gz")
with gzip.open(out, "wt", encoding="utf-8", compresslevel=9) as f:
    json.dump({"features": FEATURES, "casos": casos}, f, separators=(",", ":"), ensure_ascii=False)
print(f"OK -> {out} ({os.path.getsize(out) / 1e6:.2f} MB)")

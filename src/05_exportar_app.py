"""
05 - EXPORTACION PARA LA APP WEB

Ejecuta 04_modelo.py (que arma el panel, la variable objetivo y el dataset del dashboard),
entrena el modelo final con todo el panel y escribe en app/server/data/ los archivos que
consume la app:

    modelo.json.gz     arboles de LightGBM en formato compacto (la app los evalua en Node)
    empresas.json.gz   dataset del dashboard + resultado real 2025 + probabilidad por validacion cruzada
    panel_probabilidades.json.gz   probabilidades del panel ordenadas (anonimas, para el percentil)
    meta.json          variables (etiquetas, importancia), metricas, tabla de umbrales y calibracion

Uso (desde la raiz del repo):
    .venv/bin/python src/05_exportar_app.py
"""
import contextlib
import gzip
import json
import os
import runpy

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.metrics import average_precision_score, roc_auc_score

RAIZ = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
SALIDA = os.path.join(RAIZ, "app", "server", "data")
os.makedirs(SALIDA, exist_ok=True)

# ------------------------------------------------------------------------------
# 1. EJECUTAR 04_modelo.py EN SILENCIO Y TOMAR SUS OBJETOS
# ------------------------------------------------------------------------------
print("Ejecutando 04_modelo.py ...")
with open(os.devnull, "w") as nulo, contextlib.redirect_stdout(nulo):
    fd_err = os.dup(2)
    os.dup2(nulo.fileno(), 2)  # LightGBM escribe sus avisos por stderr
    try:
        g = runpy.run_path(os.path.join(RAIZ, "src", "04_modelo.py"))
    finally:
        os.dup2(fd_err, 2)

dashboard: pd.DataFrame = g["dashboard"]
df_maestro: pd.DataFrame = g["df_maestro"]
y: pd.Series = g["y"]
CORTE: float = float(g["corte"])
prob_oof = np.asarray(g["prob_oof"], dtype=float)
parametros = g["modelos"]["modelo_LightGBM"].get_params()

COLS_DESCRIPTIVAS = ["Razon_Social", "CIIU", "Estado_Actual", "Punto_Entrada",
                     "Concepto_Revisor_Fiscal", "Estados_Reexpresados", "Distribuyo_Utilidades"]
FEATURES = [c for c in dashboard.columns if c not in ["NIT", *COLS_DESCRIPTIVAS]]
X = dashboard[FEATURES].astype(float)
assert len(FEATURES) == 48 and X.isna().sum().sum() == 0
assert dashboard["NIT"].is_unique

# ------------------------------------------------------------------------------
# 2. MODELO FINAL: MISMOS HIPERPARAMETROS DE 04_modelo.py, ENTRENADO CON TODO EL PANEL
# ------------------------------------------------------------------------------
parametros["verbose"] = -1
modelo = LGBMClassifier(**parametros)
modelo.fit(X, y)
prob_modelo = modelo.predict_proba(X)[:, 1]
booster = modelo.booster_
contrib = booster.predict(X, pred_contrib=True)
valor_base = float(contrib[0, -1])
shap_medio = np.abs(contrib[:, :-1]).mean(axis=0)
ganancia = booster.feature_importance(importance_type="gain").astype(float)
ganancia = 100 * ganancia / ganancia.sum()

# ------------------------------------------------------------------------------
# 3. ARBOLES EN FORMATO COMPACTO (misma convencion que el modelo de texto de LightGBM:
#    hijo >= 0 es nodo interno, hijo < 0 es la hoja ~hijo)
# ------------------------------------------------------------------------------
volcado = booster.dump_model()
assert volcado["objective"].startswith("binary"), volcado["objective"]
assert volcado["feature_names"] == FEATURES


def compactar(arbol):
    n_int = arbol["num_leaves"] - 1
    t = {
        "f": [0] * n_int, "t": [0.0] * n_int, "l": [0] * n_int, "r": [0] * n_int,
        "dl": [0] * n_int, "mt": [0] * n_int, "c": [0] * n_int,
        "v": [0.0] * arbol["num_leaves"], "vc": [0] * arbol["num_leaves"],
    }
    MISSING = {"None": 0, "Zero": 1, "NaN": 2}

    def visitar(nodo):
        """Devuelve la referencia al nodo (>=0 interno, <0 hoja codificada como ~indice)."""
        if "leaf_index" in nodo:
            i = nodo["leaf_index"]
            t["v"][i] = nodo["leaf_value"]
            t["vc"][i] = nodo.get("leaf_count", 0)
            return ~i
        assert nodo["decision_type"] == "<=", nodo["decision_type"]
        i = nodo["split_index"]
        t["f"][i] = nodo["split_feature"]
        t["t"][i] = nodo["threshold"]
        t["dl"][i] = 1 if nodo["default_left"] else 0
        t["mt"][i] = MISSING[nodo["missing_type"]]
        t["c"][i] = nodo["internal_count"]
        t["l"][i] = visitar(nodo["left_child"])
        t["r"][i] = visitar(nodo["right_child"])
        return i

    if "leaf_index" in arbol["tree_structure"]:  # arbol de una sola hoja
        t["v"][0] = arbol["tree_structure"]["leaf_value"]
        t["vc"][0] = arbol["tree_structure"].get("leaf_count", 0)
    else:
        visitar(arbol["tree_structure"])
    return t


arboles = [compactar(a) for a in volcado["tree_info"]]
with gzip.open(os.path.join(SALIDA, "modelo.json.gz"), "wt", encoding="utf-8", compresslevel=9) as f:
    json.dump({"features": FEATURES, "valor_base": valor_base, "n_arboles": len(arboles),
               "arboles": arboles}, f, separators=(",", ":"))

# ------------------------------------------------------------------------------
# 4. EMPRESAS (DATASET DEL DASHBOARD + REFERENCIAS PARA CONTRASTAR CON LA REALIDAD)
# ------------------------------------------------------------------------------
ESTADOS_SANOS = ["ACTIVA", "EN ETAPA PREOPERATIVA"]
estado_2025 = df_maestro["Estado actual_2025"].astype(str)
proceso_legal = ~estado_2025.isin(ESTADOS_SANOS)
patrimonio_negativo = df_maestro["Flag_Quiebra_Patrimonial_2025"].astype(int) == 1

empresas = {
    "n": len(dashboard),
    "nit": dashboard["NIT"].astype(str).tolist(),
    "razon_social": dashboard["Razon_Social"].astype(str).tolist(),
    "ciiu": dashboard["CIIU"].astype(str).tolist(),
    "estado_actual": dashboard["Estado_Actual"].astype(str).tolist(),
    "punto_entrada": dashboard["Punto_Entrada"].astype(str).tolist(),
    "concepto_revisor_fiscal": dashboard["Concepto_Revisor_Fiscal"].astype(str).tolist(),
    "estados_reexpresados": dashboard["Estados_Reexpresados"].astype(str).tolist(),
    "distribuyo_utilidades": dashboard["Distribuyo_Utilidades"].astype(str).tolist(),
    "estado_2025": estado_2025.tolist(),
    "proceso_legal_2025": proceso_legal.astype(int).tolist(),
    "patrimonio_negativo_2025": patrimonio_negativo.astype(int).tolist(),
    "quiebra_2025": y.astype(int).tolist(),
    "prob_oof": [float(p) for p in prob_oof],
    "x": X.values.tolist(),
}
with gzip.open(os.path.join(SALIDA, "empresas.json.gz"), "wt", encoding="utf-8", compresslevel=9) as f:
    json.dump(empresas, f, separators=(",", ":"), ensure_ascii=False)

# Probabilidades del panel ordenadas y SIN vinculo con ninguna empresa: solo sirven para calcular el
# percentil de riesgo de la empresa consultada. La probabilidad de cada empresa solo se obtiene al predecir.
with gzip.open(os.path.join(SALIDA, "panel_probabilidades.json.gz"), "wt", encoding="utf-8", compresslevel=9) as f:
    json.dump(sorted(float(p) for p in prob_modelo), f, separators=(",", ":"))

# Referencia para las pruebas de Node: valores SHAP de LightGBM (pred_contrib) de 30 empresas
rng = np.random.default_rng(0)
muestra = sorted(set(rng.choice(len(X), 25, replace=False).tolist()) | set(np.argsort(prob_modelo)[-5:].tolist()))
os.makedirs(os.path.join(RAIZ, "app", "server", "test"), exist_ok=True)
with open(os.path.join(RAIZ, "app", "server", "test", "referencia_shap.json"), "w") as f:
    json.dump({"indices": muestra, "contribuciones": contrib[muestra].tolist()}, f, separators=(",", ":"))
# Probabilidades de LightGBM de todo el panel, solo para la prueba de paridad (no se despliega)
with open(os.path.join(RAIZ, "app", "server", "test", "referencia_probs.json"), "w") as f:
    json.dump([float(p) for p in prob_modelo], f, separators=(",", ":"))

# ------------------------------------------------------------------------------
# 5. METADATOS: VARIABLES, METRICAS, UMBRALES Y CALIBRACION
# ------------------------------------------------------------------------------
# (etiqueta, descripcion, formato, grupo)   formato: pct | x | num | anios | log
V = {
    "Razon_Corriente": ("Razón corriente", "Activos corrientes / pasivos corrientes. Mide si el corto plazo está cubierto. Acotada en [0, 10].", "x", "Liquidez"),
    "Prueba_Acida": ("Prueba ácida", "(Activos corrientes − inventarios) / pasivos corrientes. Liquidez sin depender de vender inventario. Acotada en [0, 10].", "x", "Liquidez"),
    "Ratio_Caja_Inmediata": ("Caja inmediata", "Efectivo / pasivos corrientes. Cuánto del corto plazo se puede pagar hoy con caja. Acotada en [0, 5].", "x", "Liquidez"),
    "Capital_Trabajo_Sobre_Activos": ("Capital de trabajo sobre activos", "(Activos corrientes − pasivos corrientes) / activos totales. Colchón operativo neto.", "pct", "Liquidez"),
    "Ratio_Cobertura_Efectivo_Inmediata": ("Cobertura con flujo operativo", "Flujo de caja operativo / pasivos corrientes. Acotada en [−1, 2].", "x", "Flujo de caja"),
    "Tasa_Agotamiento_Efectivo": ("Agotamiento de efectivo", "Caja quemada por la operación / efectivo disponible. Con 5 la empresa quema caja sin tener efectivo. Acotada en [0, 5].", "x", "Liquidez"),
    "Deficit_Corriente_Sobre_Patrimonio": ("Déficit corriente sobre patrimonio", "Cuánto exceden los pasivos corrientes a los activos corrientes, frente al patrimonio. Acotada en [0, 5].", "x", "Liquidez"),
    "Nivel_Endeudamiento": ("Nivel de endeudamiento", "Pasivos totales / activos totales.", "pct", "Endeudamiento"),
    "Colchon_Patrimonio_Sobre_Pasivos": ("Colchón patrimonio / pasivos", "Patrimonio / pasivos totales. Respaldo de los dueños frente a las deudas. Acotada en [0, 5].", "x", "Endeudamiento"),
    "Concentracion_Deuda_Corto_Plazo": ("Deuda concentrada en el corto plazo", "Pasivos corrientes / pasivos totales.", "pct", "Endeudamiento"),
    "Ratio_Financiacion_DIAN": ("Financiación con la DIAN", "Pasivos por impuestos corrientes / activos totales.", "pct", "Endeudamiento"),
    "Ratio_Deuda_Rescate_Corto_Plazo": ("Deuda financiera de corto plazo", "Otros pasivos financieros corrientes / activos totales.", "pct", "Endeudamiento"),
    "Impacto_Intereses_Sobre_Patrimonio": ("Intereses sobre patrimonio", "Costos financieros / patrimonio. Acotada en [0, 2].", "x", "Endeudamiento"),
    "Tasa_Costo_Implicito_Deuda": ("Costo implícito de la deuda", "Costos financieros / pasivos totales.", "pct", "Endeudamiento"),
    "Cobertura_Intereses": ("Cobertura de intereses", "Utilidad operativa / costos financieros. Sin costos financieros vale 10 (con utilidad) o −5 (con pérdida). Acotada en [−5, 10].", "x", "Endeudamiento"),
    "Ratio_Patrimonio_Inercial_Sobre_Activos": ("Patrimonio inercial sobre activos", "(Patrimonio + resultado del periodo) / activos totales.", "pct", "Patrimonio"),
    "Patrimonio_Tangible_Sobre_Activos": ("Patrimonio tangible sobre activos", "(Patrimonio − intangibles) / activos totales.", "pct", "Patrimonio"),
    "Patrimonio_Depurado_Sobre_Activos": ("Patrimonio depurado sobre activos", "(Patrimonio − intangibles − cartera vencida a más de 360 días) / activos totales.", "pct", "Patrimonio"),
    "Tasa_Consumo_Patrimonio": ("Consumo de patrimonio", "Pérdida del periodo / patrimonio. Vale 0 si hubo utilidad. Acotada en [0, 5].", "x", "Patrimonio"),
    "Ratio_Activos_Intangibles_Humo": ("Activos intangibles", "Activos intangibles distintos de la plusvalía / activos totales.", "pct", "Patrimonio"),
    "Peso_Mora_Proveedores_En_Patrimonio": ("Mora con proveedores sobre patrimonio", "Obligaciones vencidas con proveedores / patrimonio. Acotada en [0, 5].", "x", "Cartera y mora"),
    "Log_Activos": ("Tamaño: log de activos", "Logaritmo natural de (1 + activos totales).", "log", "Perfil"),
    "Log_Patrimonio": ("Tamaño: log de patrimonio", "Logaritmo natural de (1 + patrimonio).", "log", "Perfil"),
    "Edad_Empresa_Anios": ("Edad de la empresa", "Años entre la fecha de constitución y la fecha de corte.", "anios", "Perfil"),
    "Margen_Bruto": ("Margen bruto", "Ganancia bruta / ingresos. Acotada en [−1, 1].", "pct", "Rentabilidad"),
    "Margen_Operacional_EBIT": ("Margen operacional", "Utilidad operativa / ingresos. Acotada en [−1, 1].", "pct", "Rentabilidad"),
    "Margen_Neto": ("Margen neto", "Utilidad neta / ingresos. Acotada en [−1, 1].", "pct", "Rentabilidad"),
    "ROA_Operativo": ("ROA operativo", "Utilidad operativa / activos totales.", "pct", "Rentabilidad"),
    "ROA_Neto": ("ROA neto", "Utilidad neta / activos totales.", "pct", "Rentabilidad"),
    "ROE": ("ROE", "Utilidad neta / patrimonio. Acotada en [−2, 2].", "pct", "Rentabilidad"),
    "Rotacion_Activos_Totales": ("Rotación de activos", "Ingresos / activos totales. Acotada en [0, 10].", "x", "Eficiencia"),
    "Rotacion_Inventario": ("Rotación de inventario", "Costo de ventas / inventarios. Acotada en [0, 50].", "x", "Eficiencia"),
    "Peso_Burocracia_Admin": ("Peso de gastos administrativos", "Gastos de administración / ganancia bruta. Acotada en [0, 2].", "pct", "Eficiencia"),
    "Peso_Gasto_Ventas": ("Peso de gastos de ventas", "Gastos de ventas / ganancia bruta. Acotada en [0, 2].", "pct", "Eficiencia"),
    "Ratio_Peso_Nomina_Ingresos": ("Peso de la nómina", "Gasto en beneficios a empleados / ingresos.", "pct", "Eficiencia"),
    "Carga_Impositiva_DIAN": ("Carga impositiva", "Impuesto de renta / utilidad operativa. Vale 1 si hay impuesto pero no hay utilidad operativa.", "pct", "Eficiencia"),
    "Ratio_Dependencia_Otros_Ingresos": ("Dependencia de otros ingresos", "Otros ingresos / (ingresos + otros ingresos).", "pct", "Rentabilidad"),
    "Proporcion_ORI_Sobre_Activos": ("Otro resultado integral sobre activos", "(Resultado integral − utilidad neta) / activos totales.", "pct", "Rentabilidad"),
    "Ratio_Calidad_Ganancias": ("Calidad de las ganancias", "Flujo operativo / utilidad neta (−1 si hay pérdida y se quema caja). Acotada en [−1, 2].", "x", "Flujo de caja"),
    "Brecha_Caja_vs_Utilidad": ("Brecha caja vs utilidad", "(Flujo operativo − utilidad neta) / activos totales.", "pct", "Flujo de caja"),
    "Ratio_Flujo_Inversion_Activos": ("Flujo de inversión sobre activos", "Flujo de actividades de inversión / activos totales.", "pct", "Flujo de caja"),
    "Ratio_Flujo_Financiacion_Activos": ("Flujo de financiación sobre activos", "Flujo de actividades de financiación / activos totales.", "pct", "Flujo de caja"),
    "Ratio_Cartera_Toxica": ("Cartera vencida", "Cuentas por cobrar vencidas / saldo total por cobrar.", "pct", "Cartera y mora"),
    "Ratio_Cartera_Perdida_360d": ("Cartera vencida a más de 360 días", "Cuentas por cobrar con más de un año de mora / saldo total por cobrar.", "pct", "Cartera y mora"),
    "Ratio_Morosidad_Severa": ("Obligaciones vencidas", "Obligaciones vencidas con proveedores / pasivos corrientes.", "pct", "Cartera y mora"),
    "Ratio_Deuda_Vencida_Mas_360d": ("Obligaciones vencidas a más de 360 días", "Obligaciones con más de un año de mora / pasivos corrientes.", "pct", "Cartera y mora"),
    "Ratio_Despidos_Terminacion": ("Peso de indemnizaciones por despido", "Beneficios por terminación de contrato / gasto total en empleados.", "pct", "Señales de ajuste"),
    "Ratio_Liquidacion_Activos_Fijos": ("Venta de activos fijos", "(Ganancias + pérdidas por disposición de activos) / activos totales.", "pct", "Señales de ajuste"),
}
assert set(V) == set(FEATURES), (set(V) ^ set(FEATURES))

variables = []
for i, nombre in enumerate(FEATURES):
    col = X[nombre]
    etiqueta, descripcion, formato, grupo = V[nombre]
    variables.append({
        "nombre": nombre, "etiqueta": etiqueta, "descripcion": descripcion,
        "formato": formato, "grupo": grupo,
        "ganancia_pct": round(float(ganancia[i]), 4),
        "shap_medio": round(float(shap_medio[i]), 5),
        "estadisticas": {k: float(v) for k, v in {
            "min": col.min(), "p05": col.quantile(.05), "p25": col.quantile(.25),
            "mediana": col.median(), "p75": col.quantile(.75), "p95": col.quantile(.95),
            "max": col.max(), "media": col.mean()}.items()},
    })

yv = y.values.astype(int)
total_quiebras = int(yv.sum())
umbrales = []
for c in [0.30, 0.20, 0.15, 0.10, 0.08, 0.05, 0.03]:
    marcada = prob_oof >= c
    detectadas = int((marcada & (yv == 1)).sum())
    umbrales.append({
        "corte": c, "marcadas": int(marcada.sum()), "detectadas": detectadas,
        "falsas_alarmas": int(marcada.sum()) - detectadas,
        "recall": detectadas / total_quiebras, "precision": detectadas / max(int(marcada.sum()), 1),
    })

limites = [0, 0.03, 0.05, 0.10, 0.30, 1.01]
calibracion = []
for lo, hi in zip(limites[:-1], limites[1:]):
    m = (prob_oof >= lo) & (prob_oof < hi)
    calibracion.append({
        "desde": lo, "hasta": min(hi, 1.0), "empresas": int(m.sum()), "quiebras": int(yv[m].sum()),
        "prob_media": float(prob_oof[m].mean()), "tasa_real": float(yv[m].mean()),
    })

pred = prob_oof >= CORTE
tn = int(((~pred) & (yv == 0)).sum()); fp = int((pred & (yv == 0)).sum())
fn = int(((~pred) & (yv == 1)).sum()); tp = int((pred & (yv == 1)).sum())

meta = {
    "corte": CORTE,
    "valor_base_logit": valor_base,
    "n_empresas": int(len(yv)),
    "n_quiebras": total_quiebras,
    "tasa_base": total_quiebras / len(yv),
    "n_variables": len(FEATURES),
    "n_arboles": len(arboles),
    "hiperparametros": {k: parametros[k] for k in [
        "learning_rate", "n_estimators", "num_leaves", "max_depth", "min_child_samples", "subsample",
        "subsample_freq", "colsample_bytree", "reg_lambda", "reg_alpha", "min_split_gain", "path_smooth",
        "extra_trees", "max_bin", "random_state"]},
    "metricas_validacion_cruzada": {
        "roc_auc": float(roc_auc_score(yv, prob_oof)),
        "pr_auc": float(average_precision_score(yv, prob_oof)),
        "corte": CORTE,
        "matriz_confusion": {"verdaderos_negativos": tn, "falsos_positivos": fp,
                             "falsos_negativos": fn, "verdaderos_positivos": tp},
        "recall": tp / (tp + fn), "precision": tp / (tp + fp),
    },
    "umbrales": umbrales,
    "calibracion": calibracion,
    "variables": variables,
}
with open(os.path.join(SALIDA, "meta.json"), "w", encoding="utf-8") as f:
    json.dump(meta, f, ensure_ascii=False, separators=(",", ":"))

print("OK ->", SALIDA)
for nombre in sorted(os.listdir(SALIDA)):
    print(f"  {nombre:20s} {os.path.getsize(os.path.join(SALIDA, nombre)) / 1e6:6.2f} MB")
print(f"Corte {CORTE} | base logit {valor_base:.4f} | ROC-AUC OOF {meta['metricas_validacion_cruzada']['roc_auc']:.3f}"
      f" | rojos (modelo final) {(prob_modelo >= CORTE).sum()}")

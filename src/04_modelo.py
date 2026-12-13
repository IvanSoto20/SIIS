import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split as tr
from sklearn.ensemble import RandomForestClassifier as rd
from sklearn.metrics import confusion_matrix as cmx
from sklearn.metrics import classification_report as report
from lightgbm import LGBMClassifier as lgbmc
from xgboost import XGBClassifier as xgbc
import warnings
warnings.simplefilter(action='ignore', category=Warning)
import os
from sklearn.model_selection import StratifiedKFold, cross_val_predict



def division_segura(numerador, denominador, valor_defecto, limite_inf, limite_sup):
    # np.where: si el denominador es > 0, divide; si no, usa el valor por defecto
    resultado = np.where(denominador > 0, numerador / denominador.replace(0, np.nan), valor_defecto)
    # convertir posibles NaN/infinitos al valor por defecto
    resultado = np.nan_to_num(resultado, nan=valor_defecto)
    # acotar entre el limite inferior y superior
    return np.clip(resultado, limite_inf, limite_sup)


CARPETA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "processed")

df_2024 = pd.read_pickle(os.path.join(CARPETA, "df_maestro_con_ratios_2024.pkl"))
df_2025 = pd.read_pickle(os.path.join(CARPETA, "df_maestro_con_ratios.pkl"))

print("Datasets de ratios cargados")

#LIMPIAR 2024 CON LAS EMPRESAS QUE NO ESTABAN EN QUIEBRA
df_2024 = df_2024[(df_2024["Estado actual"].isin(['ACTIVA', 'EN ETAPA PREOPERATIVA'])) & (df_2024['Flag_Quiebra_Patrimonial'] == 0)]


df_maestro = pd.merge(df_2024, df_2025, on='NIT', how='inner', suffixes=('_2024', '_2025'))



print(pd.crosstab(df_maestro['Estado actual_2024'], df_maestro['Estado actual_2025'],margins=True).to_string())

y = (~df_maestro['Estado actual_2025'].isin(['ACTIVA', 'EN ETAPA PREOPERATIVA'])) | (df_maestro['Flag_Quiebra_Patrimonial_2025'] == 1)
y = y.astype(int)
print(y.value_counts(normalize=True))

#VAINA EXPERIMENTAL, NUEVOS RATIOS #####################################################

#BLOQUE 1

df_maestro['ROE'] = division_segura(
    df_maestro['Ganancia (pérdida) (ProfitLoss)_2024'],
    df_maestro['Patrimonio total (Equity)_2024'],
    valor_defecto=-2.0,
    limite_inf=-2.0,
    limite_sup=2.0
)
print("ROE - sanas:", df_maestro[y==0]['ROE'].median(), "| quebradas:", df_maestro[y==1]['ROE'].median())

df_maestro['ROA_Neto'] = division_segura(
    df_maestro['Ganancia (pérdida) (ProfitLoss)_2024'],
    df_maestro['Total de activos (Assets)_2024'],
    valor_defecto=-1.0, limite_inf=-1.0, limite_sup=1.0
)

df_maestro['Colchon_Patrimonio_Sobre_Pasivos'] = division_segura(
    df_maestro['Patrimonio total (Equity)_2024'],
    df_maestro['Total pasivos (Liabilities)_2024'],
    valor_defecto=5.0, limite_inf=0.0, limite_sup=5.0
)

patrimonio_inercial = df_maestro['Patrimonio total (Equity)_2024'] + df_maestro['Ganancia (pérdida) (ProfitLoss)_2024']

df_maestro['Ratio_Patrimonio_Inercial_Sobre_Activos'] = division_segura(
    patrimonio_inercial,
    df_maestro['Total de activos (Assets)_2024'],
    valor_defecto=-1.0, limite_inf=-1.0, limite_sup=1.0
)

df_maestro['Flag_Colapso_Patrimonial_Inercial'] = (patrimonio_inercial <= 0).astype(int)

perdida = np.maximum(0, -df_maestro['Ganancia (pérdida) (ProfitLoss)_2024'])

df_maestro['Tasa_Consumo_Patrimonio'] = division_segura(
    perdida,
    df_maestro['Patrimonio total (Equity)_2024'],
    valor_defecto=5.0, limite_inf=0.0, limite_sup=5.0
)

#BLOQUE 2

quema_caja = np.maximum(0, -df_maestro['Flujos de efectivo netos procedentes de (utilizados en) actividades de operación (CashFlowsFromUsedInOperatingActivities)_2024'])
df_maestro['Tasa_Agotamiento_Efectivo'] = division_segura(
    quema_caja,
    df_maestro['Efectivo y equivalentes al efectivo (CashAndCashEquivalents)_2024'],
    valor_defecto=5.0, limite_inf=0.0, limite_sup=5.0
)

df_maestro['Concentracion_Deuda_Corto_Plazo'] = division_segura(
    df_maestro['Pasivos corrientes totales (CurrentLiabilities)_2024'],
    df_maestro['Total pasivos (Liabilities)_2024'],
    valor_defecto=0.0, limite_inf=0.0, limite_sup=1.0
)

df_maestro['Impacto_Intereses_Sobre_Patrimonio'] = division_segura(
    df_maestro['Costos financieros (FinanceCosts)_2024'],
    df_maestro['Patrimonio total (Equity)_2024'],
    valor_defecto=2.0, limite_inf=0.0, limite_sup=2.0
)

df_maestro['Tasa_Costo_Implicito_Deuda'] = division_segura(
    df_maestro['Costos financieros (FinanceCosts)_2024'],
    df_maestro['Total pasivos (Liabilities)_2024'],
    valor_defecto=0.0, limite_inf=0.0, limite_sup=1.0
)

df_maestro['Rotacion_Activos_Totales'] = division_segura(
    df_maestro['Ingresos de actividades ordinarias (Revenue)_2024'],
    df_maestro['Total de activos (Assets)_2024'],
    valor_defecto=0.0, limite_inf=0.0, limite_sup=10.0
)

df_maestro['Peso_Mora_Proveedores_En_Patrimonio'] = division_segura(
    df_maestro['Total obligaciones vencidas [miembro] (CxPTotalObligacionesVencidasMiembro)_2024'],
    df_maestro['Patrimonio total (Equity)_2024'],
    valor_defecto=5.0, limite_inf=0.0, limite_sup=5.0
)

deficit = np.maximum(0, df_maestro['Pasivos corrientes totales (CurrentLiabilities)_2024'] - df_maestro['Activos corrientes totales (CurrentAssets)_2024'])
df_maestro['Deficit_Corriente_Sobre_Patrimonio'] = division_segura(
    deficit,
    df_maestro['Patrimonio total (Equity)_2024'],
    valor_defecto=5.0, limite_inf=0.0, limite_sup=5.0
)

df_maestro['Log_Activos'] = np.log1p(np.maximum(0, df_maestro['Total de activos (Assets)_2024']))
df_maestro['Log_Patrimonio'] = np.log1p(np.maximum(0, df_maestro['Patrimonio total (Equity)_2024']))

# ===== BLOQUE A: Patrimonio real depurado =====
intangibles = df_maestro['Activos intangibles distintos de la plusvalía (IntangibleAssetsOtherThanGoodwill)_2024']
cxc_vencidas = df_maestro['Valor vencidas de mas de 360 días [miembro] (CxCVencidasMasDeTrescientossesentaDiasMiembro)_2024']

df_maestro['Patrimonio_Tangible_Sobre_Activos'] = division_segura(
    df_maestro['Patrimonio total (Equity)_2024'] - intangibles,
    df_maestro['Total de activos (Assets)_2024'],
    valor_defecto=-1.0, limite_inf=-1.0, limite_sup=1.0
)

df_maestro['Patrimonio_Depurado_Sobre_Activos'] = division_segura(
    df_maestro['Patrimonio total (Equity)_2024'] - intangibles - cxc_vencidas,
    df_maestro['Total de activos (Assets)_2024'],
    valor_defecto=-1.0, limite_inf=-1.0, limite_sup=1.0
)

# ===== BLOQUE B: Utilidad core (sin otros ingresos / ORI) =====
otros_ingresos = df_maestro['Otros ingresos (OtherIncome)_2024']
utilidad_core = df_maestro['Ganancia (pérdida) (ProfitLoss)_2024'] - otros_ingresos

df_maestro['ROE_Core_Sin_Otros_Ingresos'] = division_segura(
    utilidad_core,
    df_maestro['Patrimonio total (Equity)_2024'],
    valor_defecto=-2.0, limite_inf=-2.0, limite_sup=2.0
)

df_maestro['Tasa_Consumo_Patrimonio_Core'] = division_segura(
    np.maximum(0, -utilidad_core),
    df_maestro['Patrimonio total (Equity)_2024'],
    valor_defecto=5.0, limite_inf=0.0, limite_sup=5.0
)

df_maestro['Tasa_Consumo_Patrimonio_Integral_ORI'] = division_segura(
    np.maximum(0, -df_maestro['Resultado integral total (ComprehensiveIncome)_2024']),
    df_maestro['Patrimonio total (Equity)_2024'],
    valor_defecto=5.0, limite_inf=0.0, limite_sup=5.0
)

# ===== BLOQUE C: Presion de gastos fijos =====
gastos_admin = df_maestro['Gastos de administración (AdministrativeExpense)_2024']
gastos_ventas = df_maestro['Gastos de ventas (DistributionCosts)_2024']

df_maestro['Presion_Gastos_Fijos_Sobre_Patrimonio'] = division_segura(
    gastos_admin + gastos_ventas,
    df_maestro['Patrimonio total (Equity)_2024'],
    valor_defecto=10.0, limite_inf=0.0, limite_sup=10.0
)

df_maestro['Ratio_Costos_Totales_Sobre_Ingresos'] = division_segura(
    df_maestro['Costo de ventas (CostOfSales)_2024'] + gastos_admin + gastos_ventas + df_maestro['Costos financieros (FinanceCosts)_2024'],
    df_maestro['Ingresos de actividades ordinarias (Revenue)_2024'],
    valor_defecto=3.0, limite_inf=0.0, limite_sup=3.0
)

# ===== BLOQUE D: Deuda neta y liquidez atrapada =====
efectivo = df_maestro['Efectivo y equivalentes al efectivo (CashAndCashEquivalents)_2024']

df_maestro['Deuda_Neta_Sobre_Patrimonio'] = division_segura(
    np.maximum(0, df_maestro['Total pasivos (Liabilities)_2024'] - efectivo),
    df_maestro['Patrimonio total (Equity)_2024'],
    valor_defecto=20.0, limite_inf=0.0, limite_sup=20.0
)

df_maestro['Proporcion_Activo_Corriente_Atrapado'] = division_segura(
    df_maestro['Inventarios corrientes (Inventories)_2024'] + df_maestro['Cuentas comerciales por cobrar y otras cuentas por cobrar corrientes (TradeAndOtherCurrentReceivables)_2024'],
    df_maestro['Activos corrientes totales (CurrentAssets)_2024'],
    valor_defecto=1.0, limite_inf=0.0, limite_sup=1.0
)

# ===== BLOQUE E: Deuda dura (bancos + DIAN) =====
df_maestro['Deuda_Dura_Corto_Plazo_Sobre_Patrimonio'] = division_segura(
    df_maestro['Otros pasivos financieros corrientes (OtherCurrentFinancialLiabilities)_2024'] + df_maestro['Pasivos por impuestos corrientes, corriente (CurrentTaxLiabilitiesCurrent)_2024'],
    df_maestro['Patrimonio total (Equity)_2024'],
    valor_defecto=5.0, limite_inf=0.0, limite_sup=5.0
)



###############################################################

columnas_x = (list(df_maestro.loc[:, 'Flag_Reexpresion_Contable_2024':'Flag_Desespero_Gerencial_2024'].columns) + ['Edad_Empresa_Anios_2024'])
x = df_maestro[columnas_x].copy()
columnas_eliminar = ['Flag_Quiebra_Patrimonial_2024',
    'Ratio_Supervivencia_Venta_Activos_2024',
    'Flag_Rescate_Socios_En_Rojos_2024',
    'Flag_Rojos_Por_Impuestos_2024',
    'Ratio_Inyeccion_Capital_Activos_2024',
    'Flag_Inyeccion_Capital_Socios_2024',
    'Flag_Maquillaje_Patrimonial_ORI_2024',
    'Flag_Alerta_Revisor_Fiscal_2024',
    'Flag_Zombi_ORI_Neto_2024',
    'Flag_Distribucion_Utilidades_2024',
    'Flag_Default_Sin_Efectivo_2024',
    'Flag_Sin_Ingresos_Operacionales_2024',
    'Flag_Reexpresion_Contable_2024',
    'Flag_Desespero_Gerencial_2024',
    'Flag_Falsa_Liquidez_Cartera_2024',
    'Flag_Doble_Sangria_Caja_2024',
    'Flag_Zombi_Caja_2024',
    'Flag_Sobrevive_Por_Otros_Ingresos_2024',
    'Flag_Cartera_Perdida_360d_2024',
    'Flag_Cobro_Juridico_Proveedores_2024']
x = x.drop(columns=columnas_eliminar)

############MUDANZA###########

#BLOQUE 1

x['ROE'] = df_maestro['ROE']
x['ROA_Neto'] = df_maestro['ROA_Neto']
x['Colchon_Patrimonio_Sobre_Pasivos'] = df_maestro['Colchon_Patrimonio_Sobre_Pasivos']
x['Ratio_Patrimonio_Inercial_Sobre_Activos'] = df_maestro['Ratio_Patrimonio_Inercial_Sobre_Activos']
#x['Flag_Colapso_Patrimonial_Inercial'] = df_maestro['Flag_Colapso_Patrimonial_Inercial']
x['Tasa_Consumo_Patrimonio'] = df_maestro['Tasa_Consumo_Patrimonio']

# BLOQUE 2

x['Tasa_Agotamiento_Efectivo'] = df_maestro['Tasa_Agotamiento_Efectivo']
x['Concentracion_Deuda_Corto_Plazo'] = df_maestro['Concentracion_Deuda_Corto_Plazo']
x['Impacto_Intereses_Sobre_Patrimonio'] = df_maestro['Impacto_Intereses_Sobre_Patrimonio']
x['Tasa_Costo_Implicito_Deuda'] = df_maestro['Tasa_Costo_Implicito_Deuda']
x['Rotacion_Activos_Totales'] = df_maestro['Rotacion_Activos_Totales']
x['Peso_Mora_Proveedores_En_Patrimonio'] = df_maestro['Peso_Mora_Proveedores_En_Patrimonio']
x['Deficit_Corriente_Sobre_Patrimonio'] = df_maestro['Deficit_Corriente_Sobre_Patrimonio']
x['Log_Activos'] = df_maestro['Log_Activos']
x['Log_Patrimonio'] = df_maestro['Log_Patrimonio']

# BLOQUE A
x['Patrimonio_Tangible_Sobre_Activos'] = df_maestro['Patrimonio_Tangible_Sobre_Activos']
x['Patrimonio_Depurado_Sobre_Activos'] = df_maestro['Patrimonio_Depurado_Sobre_Activos']
# BLOQUE B
#x['ROE_Core_Sin_Otros_Ingresos'] = df_maestro['ROE_Core_Sin_Otros_Ingresos']
#x['Tasa_Consumo_Patrimonio_Core'] = df_maestro['Tasa_Consumo_Patrimonio_Core']
#x['Tasa_Consumo_Patrimonio_Integral_ORI'] = df_maestro['Tasa_Consumo_Patrimonio_Integral_ORI']
# BLOQUE C
#x['Presion_Gastos_Fijos_Sobre_Patrimonio'] = df_maestro['Presion_Gastos_Fijos_Sobre_Patrimonio']
#x['Ratio_Costos_Totales_Sobre_Ingresos'] = df_maestro['Ratio_Costos_Totales_Sobre_Ingresos']
# BLOQUE D
#x['Deuda_Neta_Sobre_Patrimonio'] = df_maestro['Deuda_Neta_Sobre_Patrimonio']
#x['Proporcion_Activo_Corriente_Atrapado'] = df_maestro['Proporcion_Activo_Corriente_Atrapado']
# BLOQUE E
#x['Deuda_Dura_Corto_Plazo_Sobre_Patrimonio'] = df_maestro['Deuda_Dura_Corto_Plazo_Sobre_Patrimonio']

########MUDANZA##################

print(x.shape)

x_train, x_test, y_train, y_test = tr(x, y, test_size=0.20, random_state=42, stratify=y)
print("Estructura la matriz cde caracteristicas del entrenamiento")
print(x_train.shape, x_test.shape)
print("Conteo de empresas sanas y quebradas vector y train")
print(y_train.value_counts())
print("Conteo de empresas sanas y quebradas vector y test")
print(y_test.value_counts())

modelos = { 

"modelo_LightGBM" : lgbmc(
    learning_rate=0.018, n_estimators=550, num_leaves=30, max_depth=6,
    min_child_samples=26, subsample=0.97, subsample_freq=1, colsample_bytree=0.57,
    reg_lambda=0.73, reg_alpha=0.08, min_split_gain=0.45, path_smooth=13.8,
    extra_trees=True, max_bin=127, random_state=42
)
}

corte = 0.1

for nombre, modelo in modelos.items():
    modelo.fit(x_train, y_train)
    probabilidad = modelo.predict_proba(x_test)[:,1]
    test = (probabilidad >= corte).astype(int)
    print("MODELO:", nombre)
    print(cmx(y_test, test))
    print(report(y_test, test)) 


modelo_imp = lgbmc(
    learning_rate=0.018, n_estimators=550, num_leaves=30, max_depth=6,
    min_child_samples=26, subsample=0.97, subsample_freq=1, colsample_bytree=0.57,
    reg_lambda=0.73, reg_alpha=0.08, min_split_gain=0.45, path_smooth=13.8,
    extra_trees=True, max_bin=127, random_state=42
)
modelo_imp.fit(x_train, y_train)
importancia = pd.Series(
    modelo_imp.booster_.feature_importance(importance_type='gain'),
    index=x.columns
).sort_values(ascending=False)
importancia = 100 * importancia / importancia.sum()
print("=== IMPORTANCIA DE VARIABLES (% de ganancia) ===")
print(importancia.to_string())

# ============================================================
# EVALUACION OOF 
# ============================================================
from sklearn.model_selection import StratifiedKFold, cross_val_predict

skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

prob_oof = cross_val_predict(
    modelos["modelo_LightGBM"], x, y, cv=skf, method="predict_proba"
)[:, 1]

pred_oof = (prob_oof >= corte).astype(int)

print("=== EVALUACION OOF  ===")
print(cmx(y, pred_oof))
print(report(y, pred_oof))

# DATASET PARA EL DASHBOARD: NIT + DATOS DESCRIPTIVOS DE 2024 + RATIOS DEL MODELO (SIN MONTOS EN BRUTO)
columnas_descriptivas = {
    'Razón social de la sociedad_2024': 'Razon_Social',
    'Clasificación Industrial Internacional Uniforme Versión 4 A.C (CIIU)_2024': 'CIIU',
    'Estado actual_2024': 'Estado_Actual',
    'Punto de Entrada_2024': 'Punto_Entrada',
    'Concepto del Revisor fiscal en su informe_2024': 'Concepto_Revisor_Fiscal',
    'Estos estados financieros presentan información reexpresada?_2024': 'Estados_Reexpresados',
    'El Máximo Órgano Social aprobó distribuir utilidades del ejercicio inmediatamente anterior_2024': 'Distribuyo_Utilidades',
}

dashboard = pd.concat([
    df_maestro[['NIT']],
    df_maestro[list(columnas_descriptivas)].rename(columns=columnas_descriptivas),
    x.rename(columns=lambda c: c.removesuffix('_2024')),
], axis=1)

print("Dataset del dashboard:", dashboard.shape)
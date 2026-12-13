"""
07 - EMPRESA FICTICIA DE EJEMPLO PARA LA APP (riesgo alto)

Genera, con el formato de la plantilla de la app (concepto; valor), una empresa inventada pero verosimil cuyos
estados financieros de 2024 el modelo marca en ROJO. Sirve para probar la app "en frio" con datos propios.

La empresa NO existe: el NIT y el nombre fueron verificados contra el dataset y no coinciden con ninguna empresa.
Las cifras cuadran contablemente (activos = pasivos + patrimonio; bruta = ingresos - costo; etc.) para que el ejemplo
no dispare advertencias de coherencia. La prueba app/server/test/ejemplo.test.js comprueba que sigue dando rojo.

Salidas (se sirven como archivos estaticos de la app):
    app/public/ejemplos/ejemplo-empresa-riesgo-alto.csv
    app/public/ejemplos/ejemplo-empresa-riesgo-alto.xlsx

Uso (desde la raiz del repo):
    .venv/bin/python src/07_ejemplo_empresa_ficticia.py
"""
import json
import os

from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill

RAIZ = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
SALIDA = os.path.join(RAIZ, "app", "public", "ejemplos")
CAMPOS = json.load(open(os.path.join(RAIZ, "app", "shared", "campos.json"), encoding="utf-8"))["campos"]

EMPRESA = [
    ("Razón social (opcional)", "Distribuciones Alimentarias del Valle S.A.S."),
    ("NIT (opcional)", "901482736"),
    ("Actividad económica (opcional)", "G4631 - Comercio al por mayor de productos alimenticios"),
    ("Fecha de constitución (opcional)", "2016-03-14"),
    ("Fecha de corte (opcional)", "2024-12-31"),
    ("Concepto del revisor fiscal (sin revisor / limpio / con salvedad / negativo / abstención)", "Con salvedad"),
    ("Estados financieros reexpresados (Sí/No)", "No"),
    ("Distribuyó utilidades (Sí/No)", "No"),
    ("Cifras en", "pesos"),
]

# Cifras en pesos, cierre 31-dic-2024. Mayorista de abarrotes con ventas estancadas, margen bruto de 12,6 %,
# deuda financiera de corto plazo alta, cartera y proveedores vencidos y caja casi agotada.
V = {
    # Estado de situación financiera
    "activos_totales": 4_620_000_000,          # = pasivos + patrimonio
    "pasivos_totales": 4_430_000_000,
    "patrimonio": 190_000_000,                 # positivo pero casi agotado por la pérdida del año
    "activos_corrientes": 2_710_000_000,       # efectivo 42 + cartera 1.480 + inventarios 1.120 + otros 68
    "pasivos_corrientes": 3_860_000_000,       # razón corriente 0,70
    "efectivo": 42_000_000,
    "inventarios": 1_120_000_000,
    "cxc_corrientes": 1_480_000_000,
    "intangibles": 0,
    "impuestos_corrientes": 265_000_000,
    "otros_pasivos_financieros_corrientes": 1_510_000_000,
    # Estado de resultados
    "ingresos": 5_800_000_000,
    "costo_ventas": 5_070_000_000,
    "ganancia_bruta": 730_000_000,             # = ingresos - costo de ventas
    "gastos_administracion": 590_000_000,
    "gastos_ventas": 480_000_000,
    "ebit": -302_000_000,                      # = bruta - administración - ventas + otros ingresos
    "costos_financieros": 436_000_000,
    "otros_ingresos": 38_000_000,
    "impuesto_renta": 0,
    "ganancia_neta": -738_000_000,             # = EBIT - costos financieros - impuesto
    "resultado_integral": -738_000_000,
    # Flujo de efectivo
    "flujo_operacion": -420_000_000,
    "flujo_inversion": -60_000_000,
    "flujo_financiacion": 385_000_000,
    # Notas
    "cxc_total": 1_480_000_000,
    "cxc_vencidas": 760_000_000,
    "cxc_vencidas_360": 390_000_000,
    "cxp_vencidas": 1_050_000_000,
    "cxp_vencidas_360": 410_000_000,
    "ganancia_venta_activos": 0,
    "perdida_venta_activos": 0,
    "gasto_terminacion": 0,
    "gasto_empleados": 1_090_000_000,
}
assert set(V) == {c["id"] for c in CAMPOS}, "faltan campos del catalogo"

# Coherencia contable (si algo cambia, el ejemplo seguiria cuadrando)
assert V["activos_totales"] == V["pasivos_totales"] + V["patrimonio"]
assert V["ganancia_bruta"] == V["ingresos"] - V["costo_ventas"]
assert V["ebit"] == V["ganancia_bruta"] - V["gastos_administracion"] - V["gastos_ventas"] + V["otros_ingresos"]
assert V["ganancia_neta"] == V["ebit"] - V["costos_financieros"] - V["impuesto_renta"]
assert V["activos_corrientes"] <= V["activos_totales"] and V["pasivos_corrientes"] <= V["pasivos_totales"]

filas = list(EMPRESA)
for c in CAMPOS:
    filas.append((f"{c['etiqueta']}{' (obligatorio)' if c['requerido'] else ''}", V[c["id"]]))

os.makedirs(SALIDA, exist_ok=True)

# --- CSV con punto y coma (lo abre Excel en español) y sin separadores de miles, igual que la plantilla
ruta_csv = os.path.join(SALIDA, "ejemplo-empresa-riesgo-alto.csv")
with open(ruta_csv, "w", encoding="utf-8-sig", newline="") as f:
    f.write("Concepto;Valor\n")
    for k, v in filas:
        f.write(f"{k};{v}\n")

# --- XLSX equivalente, para abrirlo y copiar las celdas hacia la app
wb = Workbook()
ws = wb.active
ws.title = "Datos"
ws.append(["Concepto", "Valor"])
for k, v in filas:
    ws.append([k, v])
ws["A1"].font = ws["B1"].font = Font(bold=True, color="FFFFFF")
ws["A1"].fill = ws["B1"].fill = PatternFill("solid", fgColor="0E4A50")
ws.column_dimensions["A"].width = 62
ws.column_dimensions["B"].width = 26
for fila in ws.iter_rows(min_row=2, min_col=2, max_col=2):
    for celda in fila:
        celda.alignment = Alignment(horizontal="right")
        if isinstance(celda.value, int):
            celda.number_format = "#,##0;(#,##0)"
inicio = len(EMPRESA) + 2
for fila in ws.iter_rows(min_row=inicio, max_row=ws.max_row, max_col=1):
    if "(obligatorio)" in str(fila[0].value):
        fila[0].font = Font(bold=True)
ws.freeze_panes = "A2"
aviso = wb.create_sheet("Aviso")
aviso["A1"] = "Empresa FICTICIA creada solo para probar la app. El nombre, el NIT y las cifras son inventados."
aviso["A2"] = "Copia las columnas A y B de la hoja «Datos» y pégalas en «Mi empresa → Pegar o subir desde Excel»."
aviso.column_dimensions["A"].width = 110
ruta_xlsx = os.path.join(SALIDA, "ejemplo-empresa-riesgo-alto.xlsx")
wb.save(ruta_xlsx)

print("OK ->", ruta_csv)
print("OK ->", ruta_xlsx)

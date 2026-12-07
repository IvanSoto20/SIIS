# Plan del EDA: predicción de insolvencia empresarial (SIIS 2024 → 2025)

Documento vivo. Sirve para tres cosas:
1. Que el autor del proyecto construya el EDA paso a paso por su cuenta.
2. Que cualquier asistente (en esta u otra conversación, con este u otro modelo) retome el trabajo sin perder contexto.
3. Dejar registradas las cifras de control verificadas, para detectar errores al reproducir cada paso.

Última actualización: 2026-12-07. Estado: plan aprobado, EDA sin iniciar (Paso 0 pendiente). Cifras de control verificadas contra `py/*.pkl` y `py/script_cuatro_modelo.py` de la rama `main` en esa fecha.

---

## 0. Cómo usar este documento

**Si eres el autor:** avanza en orden. Cada paso tiene objetivo, por qué, qué hacer, pistas técnicas, entregable, cómo interpretarlo y una cifra de control. Si tu resultado no coincide con la cifra de control, detente y revisa antes de seguir. Marca el avance en la sección 8.

**Si eres un asistente retomando el trabajo:**
- Lee primero las secciones 1 a 3 (contexto, convenciones y estado de archivos).
- Pregunta al autor en qué paso va y pídele que pegue su código o su salida más reciente.
- El script de modelado vigente es `py/script_cuatro_modelo.py` en `main` (14.5 KB, verificado el 2026-12-07). Si el autor lo modificó después en su máquina, pídele que lo suba antes de usarlo como referencia.
- Respeta las convenciones de la sección 2. Son preferencias explícitas del autor.

---

## 1. Contexto del proyecto (resumen ejecutivo)

### 1.1 Objetivo
Predecir si una sociedad colombiana que hoy está sana **entrará en insolvencia el año siguiente**, usando solo sus estados financieros. El objetivo final es **binario** (quiebra / no quiebra). El enfoque anterior de semáforo de 4 zonas se abandonó por decisión del autor.

### 1.2 Fuente y preparación (Fases 1 a 4, ya ejecutadas)
- Fuente: Superintendencia de Sociedades (SIIS), cortes 2024 y 2025, régimen Pymes individuales.
- Se integraron 9 de 17 anexos (Carátula, Balance 210030, Resultados 310030, ORI 410030, Flujos 520000, Patrimonio 610010, CxC 801000, CxP 801600, Otras ganancias 801800b). Detalle en el informe técnico de preparación de datos (PDF del autor).
- `py/script_uno*.py`: consolidación por NIT, deduplicación por última Fecha de Corte, merges `how='left'` sobre Carátula con escudos de unicidad.
- `py/script_dos_limpieza*.py`: reparación de fechas de constitución (8 reglas regex), `Edad_Empresa_Anios`, imputación categórica, eliminación de 2 NIT sin balance en 2024, imputación semántica NaN → 0 en subcuentas, corrección de "tres ceros de más" y de signos.
- `py/script_tres_ratios*.py`: 52 indicadores (34 continuos incluida la edad, 18 banderas `Flag_*`), divisiones protegidas con `np.where` y acotadas con `.clip()`.
- Resultado: `df_maestro_con_ratios_2024.pkl` (22,804 × 94) y `df_maestro_con_ratios.pkl` (2025, 23,005 × 94), 0 nulos y 0 infinitos en los indicadores.

### 1.3 Diseño del panel y variable objetivo
- Panel longitudinal t−1 → t: X con datos de **2024**, y con datos de **2025**. Ninguna columna de 2025 entra a X.
- Población: empresas jurídicamente sanas en 2024 (`Estado actual` ∈ {ACTIVA, EN ETAPA PREOPERATIVA}) y con `Flag_Quiebra_Patrimonial == 0`, que además aparecen en 2025. Resultado: **19,937 empresas**.
- `y = 1` si en 2025 la empresa salió de los estados sanos (proceso concursal) **o** tiene patrimonio negativo. Resultado: **304 positivos (1.5248%)**, desbalance **64.58 : 1**.

### 1.4 Decisiones de modelado ya tomadas (Fase 5) y por qué
| Decisión | Evidencia |
|---|---|
| Evaluar con validación cruzada (OOF, `StratifiedKFold(5)`), no con el test 80/20 | El test tiene solo 61 positivos; el recall variaba hasta ±0.07 según la partición. |
| Algoritmo: LightGBM | Superó a RandomForest y XGBoost; maneja NaN de forma nativa. |
| Sin `class_weight` ni `scale_pos_weight` + regularización | ROC OOF 0.835 → 0.874 y recall@top10% 0.57 → 0.65. Los pesos causaban sobreajuste e inflaban las probabilidades. |
| Hiperparámetros afinados (Anexo B) | PR-AUC OOF 0.249 → 0.260, sin más sobreajuste (ROC en train más bajo). Medido con la configuración que aún incluía las banderas. |
| Variables: 32 base + 16 construidas (Bloques 1, 2 y A) = 48 | Los bloques 1, 2 y A dieron el mejor PR-AUC OOF entre las combinaciones probadas, 0.228 frente a 0.199 de la base sola (medido con el modelo previo a la regularización). Luego se eliminaron todas las banderas `Flag_*` porque su importancia era cercana a 0 y quitarlas no cambió el desempeño (Anexo A). |

### 1.5 Resultado final del modelo (OOF, corte 0.10)
TP 114, FN 190, FP 369, TN 19,264 → **recall 0.375, precisión 0.236, F1 0.29**. ROC ≈ 0.872, PR-AUC ≈ 0.26. Detalle en el Anexo B.

### 1.6 Lo que se probó y NO funcionó (no repetir sin una idea nueva)
| Intento | Resultado medido |
|---|---|
| Variable "combo de alarmas" | Redundante: mismo recall, más falsas alarmas. |
| Índices sintéticos (Altman, Asfixia, Score de alerta) | Bajaron el recall. |
| Variables relativas al sector (`_vs_Sector`) | Sin aporte en OOF. |
| Bloques B, C, D, E | Sin aporte sobre 1 + 2 + A: todas las combinaciones quedaron entre PR-AUC 0.222 y 0.228 (ruido). Medido con el modelo previo a la regularización. |
| Trayectoria 2023 → 2024 | ROC 0.8738 → 0.8736. `Perdida_acum_2a_sobre_EQ` tuvo 23.8% de importancia sin mejorar nada. |
| Segunda cohorte 2023 → 2024 (+267 positivos) | Recall 106 → 105. |
| Transiciones históricas 2021 a 2024, anexos 520000/801500/801700 y modelo en cascada (enfoque semáforo) | Sin mejora en la zona de alto riesgo. |

Conclusión: con estos datos el techo está cerca de ROC 0.87 a 0.88. Lo que podría subirlo es información externa (base de insolvencia de Supersociedades, DIAN, RUES, SECOP), fuera del alcance actual.

---

## 2. Convenciones de trabajo (preferencias explícitas del autor)

1. **Modo profesor.** El asistente explica el concepto y el porqué de cada paso; el autor escribe el código. No entregar bloques completos para copiar y pegar, salvo que el autor lo pida.
2. **Paso a paso.** Un paso a la vez; confirmar que se entendió antes de avanzar.
3. **Honestidad.** Decir con claridad qué sirve y qué no, aunque el autor insista. Si algo está mal, decirlo. Si el asistente se equivoca, reconocerlo.
4. **Medir antes de decidir.** Cualquier decisión sobre el modelo se toma con OOF, nunca con el test de 61 positivos.
5. **Cero fuga de datos.** Nada de 2025 en X. Verificar con `[c for c in X.columns if '2025' in c]`.
6. **Tiempos acotados.** Dar estimación de tiempo con un tope máximo, y checkpoints visibles en tareas largas.
7. Idioma: español.

---

## 3. Estado de archivos, rutas y entorno

### 3.1 Dónde está cada cosa
| Elemento | Ubicación |
|---|---|
| Repositorio | `IvanSoto20/SIIS`, rama `main` (contiene solo `SIIS/` y `py/`). La rama `fase5-optimizacion-tendencias-2023-2024`, la PR #1 y la carpeta `fase5_optimizacion/` (enfoque semáforo, descartado) ya no existen en GitHub. |
| Copia local del autor | `C:\Users\ASUS\OneDrive\Desktop\Proyectos\Semillero\` (carpeta `py/` con scripts y `.pkl`). |
| Datos crudos SIIS | `SIIS/` (corte principal) y `SIIS/pymes_individuales-2021` a `-2024`. |
| Datasets limpios | `py/df_maestro_con_ratios_2024.pkl`, `py/df_maestro_con_ratios.pkl` (también `*_crudo*` y `*_limpio*`). |
| Script de modelado vigente | `py/script_cuatro_modelo.py` en `main`. Contiene los bloques 1, 2, A, B, C, D y E; en X solo entran 1, 2 y A. |
| Este plan | `docs/PLAN_EDA.md`. |

### 3.2 Entorno
- Librerías: `pandas numpy matplotlib seaborn scipy scikit-learn jupyter ipykernel` (y `lightgbm` para el modelado).
- En VS Code, seleccionar como kernel del notebook el mismo intérprete donde se instalaron las librerías.
- **`__file__` no existe dentro de un notebook.** En VS Code el directorio de trabajo del notebook es, por defecto, la carpeta donde está el `.ipynb`. Usar rutas relativas a esa carpeta mediante `pathlib.Path`.

---

## 4. Diseño del EDA

### 4.1 Preguntas que el EDA debe responder
| # | Pregunta | Pasos |
|---|---|---|
| P1 | ¿Los datos son confiables y cómo se llegó a la población de 19,937? | 2, 3, 4 |
| P2 | ¿Qué tan raro es el evento y de qué se compone? | 5 |
| P3 | ¿Qué limitaciones tiene la población (supervivencia, alcance)? | 6, 7 |
| P4 | ¿Quiénes son las empresas (sector, tamaño, edad)? | 7 |
| P5 | ¿Cómo se distribuyen los indicadores y qué huellas dejó la limpieza? | 8 |
| P6 | ¿Qué diferencia a las empresas que quiebran? | 9 |
| P7 | ¿Las banderas y las señales combinadas anticipan el riesgo? | 10, 11 |
| P8 | ¿Qué tan redundantes son las variables? | 12 |
| P9 | ¿Qué aportan las variables construidas en la Fase 5? | 13 |

### 4.2 Reglas metodológicas
1. **Población de análisis:** el EDA bivariado se hace sobre el panel de 19,937 (X 2024, y 2025). El contexto transversal (Pasos 3 y 5) puede usar los cortes completos.
2. **No usar la partición train/test del modelo** para el EDA. El EDA es descriptivo. Limitación conocida: explorar la relación X–y en todo el panel y luego evaluar con OOF en el mismo panel introduce un sesgo optimista pequeño; se declara en la síntesis.
3. **Desbalance en gráficos:** con 304 contra 19,633, un histograma con conteos esconde la clase 1. Usar densidades normalizadas por clase (`stat="density"`, `common_norm=False` en seaborn) o tasas.
4. **Siempre reportar `n` y la tasa base (1.52%)** en las figuras bivariadas, para que el lector compare.
5. **Medianas y cuartiles antes que medias:** las variables son asimétricas y están acotadas.
6. **Montos en escala logarítmica** (activos, patrimonio).
7. **Títulos que digan el hallazgo**, no solo el nombre de la variable. Ejemplo: "Las empresas que quiebran deben el 81% de sus activos", en vez de "Nivel de endeudamiento".
8. **Colores fijos:** un color para sanas (gris o azul) y otro para quiebra (rojo), iguales en todo el notebook.

### 4.3 Estructura de cada sección del notebook
1. Celda Markdown: pregunta, por qué importa y qué se va a hacer.
2. Celdas de código: cálculo, tabla, gráfica (guardada en `reports/figures/`).
3. Celda Markdown "Lectura": qué muestra el resultado, con cifras, y qué implica para el modelo.

### 4.4 Figuras (nombres de archivo)
Las marcadas con ★ son candidatas a la presentación.

| Archivo | Contenido | Paso |
|---|---|---|
| `fig01_nulos_origen.png` | % de nulos por columna en los datos crudos | 3 |
| `fig02_embudo_poblacion.png` ★ | Embudo 22,804 → 19,937 | 4 |
| `fig03_matriz_transicion.png` | Estado legal 2024 vs 2025 | 5 |
| `fig04_composicion_objetivo.png` | Legal, patrimonial, ambos | 5 |
| `fig05_desbalance.png` ★ | 98.48% vs 1.52% | 5 |
| `fig06_supervivencia.png` | Perfil retenidas vs perdidas | 6 |
| `fig07_sectores.png` | Top 10 divisiones CIIU y tasa de quiebra | 7 |
| `fig08_tamano_edad.png` | Distribución de tamaño y edad, tasa por tramo | 7 |
| `fig09_ceros_y_limites.png` | % de ceros y acumulación en límites del clip | 8 |
| `fig10_distribuciones_por_clase.png` ★ | Ratios clave, sanas vs quiebra | 9 |
| `fig11_ranking_auc.png` | Poder de separación univariado | 9 |
| `fig12_curvas_riesgo_deciles.png` ★ | Tasa de quiebra por decil | 9 |
| `fig13_banderas_lift.png` ★ | Prevalencia y lift de las banderas | 10 |
| `fig14_escalera_alarmas.png` ★ | 0 a 4 alarmas: 0.47% → 25% | 11 |
| `fig15_correlacion_spearman.png` | Mapa de calor de correlaciones | 12 |
| `fig16_variables_construidas.png` ★ | Señal de las variables de la Fase 5 | 13 |

---

## 5. Estructura del notebook `01_EDA_insolvencia.ipynb`

| Sección | Paso | Tiempo estimado (máximo) |
|---|---|---|
| Preparación | 0 | 20 min (40) |
| Título, objetivo y preguntas | 1 | 10 min (20) |
| Carga y auditoría de integridad | 2 | 15 min (30) |
| Calidad de los datos de origen | 3 | 25 min (45) |
| Construcción del panel (embudo) | 4 | 30 min (50) |
| Variable objetivo y desbalance | 5 | 30 min (50) |
| Sesgo de supervivencia | 6 | 20 min (40) |
| Perfil de la población | 7 | 30 min (50) |
| Univariado de indicadores | 8 | 30 min (50) |
| Bivariado: qué distingue a la quiebra | 9 | 60 min (90) |
| Banderas forenses | 10 | 30 min (45) |
| Señales combinadas | 11 | 20 min (30) |
| Correlaciones | 12 | 25 min (40) |
| Variables construidas (Fase 5) | 13 | 45 min (75) |
| Síntesis y puente al modelado | 14 | 30 min (45) |
| Cierre técnico y publicación | 15 | 15 min (30) |
| **Total** | | **≈ 7.5 h (máximo ≈ 11 h)** |

---

## 6. Pasos detallados

### Paso 0. Preparación del entorno
**Objetivo:** dejar el notebook listo para trabajar sin problemas de rutas.
**Por qué:** la mitad de los errores de un notebook son de ruta o de kernel. Resolverlo una vez evita perder tiempo en cada paso.
**Qué hacer:**
1. Instalar las librerías de la sección 3.2.
2. Crear (si no existen) las carpetas `notebooks/` y `reports/figures/` en la raíz del proyecto. Ubicar el notebook en `notebooks/01_EDA_insolvencia.ipynb`.
3. Primera celda: imports, configuración de estilo y **dos constantes de ruta**: una para los datos y otra para las figuras. Mientras no se reorganice el repo, la de datos apunta a `../py`; después se cambia a `../data/processed`. Es la única línea que habrá que tocar.
4. Escribir una función pequeña `guardar_figura(nombre)` que guarde la figura actual en la carpeta de figuras.
**Pistas:** `from pathlib import Path`; `Path("..") / "py"`; `plt.savefig(ruta, dpi=150, bbox_inches="tight")`; `sns.set_theme(style="whitegrid")`.
**Checkpoint:** la celda corre sin error y `(RUTA_DATOS / "df_maestro_con_ratios_2024.pkl").exists()` devuelve `True`.
**Errores comunes:** kernel equivocado (`ModuleNotFoundError`); usar `__file__` (no existe en notebooks).

### Paso 1. Título, objetivo y preguntas guía
**Objetivo:** que quien abra el notebook en GitHub entienda en 30 segundos de qué trata.
**Por qué:** un EDA es una historia. Las preguntas de la sección 4.1 son el guion.
**Qué hacer:** celda Markdown con título, objetivo (sección 1.1), fuente, definición del panel y la lista de preguntas P1 a P9.
**Checkpoint:** se lee bien en la vista previa del notebook.

### Paso 2. Carga y auditoría de integridad
**Objetivo:** confirmar que los datos que se analizan son los esperados.
**Por qué:** si los datos cargados no coinciden con lo documentado, todo el EDA queda en duda.
**Qué hacer:** cargar los dos `.pkl`; revisar forma, unicidad del NIT, tipos de datos, nulos e infinitos en los 52 indicadores (rango `Flag_Reexpresion_Contable` a `Flag_Desespero_Gerencial` más `Edad_Empresa_Anios`).
**Pistas:** `.shape`, `.info()`, `df["NIT"].is_unique`, `.isna().sum().sum()`, `np.isinf(...)` sobre `select_dtypes("number")`, `df.loc[:, "A":"B"]`.
**Checkpoint:** 2024 = (22,804, 94); 2025 = (23,005, 94); NIT único en ambos; 52 indicadores con 0 nulos y 0 infinitos.
**Lectura esperada:** los datos llegan limpios porque las Fases 1 a 4 se ocuparon de ello. Citar el informe de preparación.

### Paso 3. Calidad de los datos de origen
**Objetivo:** mostrar el estado de los datos antes de la limpieza y justificar las decisiones de imputación.
**Por qué:** el lector debe saber que el 0 de muchas variables significa "no reportado" y que eso deja huella en las distribuciones (Paso 8).
**Qué hacer:**
1. Cargar `df_maestro_crudo_2024.pkl` y calcular el % de nulos por columna. Graficar las 15 columnas con más nulos (barras horizontales).
2. Resumir en Markdown las reparaciones del informe: fechas, 2 NIT sin balance, NaN → 0, "tres ceros de más", signos.
3. Opcional: la mediana de `Edad_Empresa_Anios` usada para imputar los 7 casos sin fecha.
**Pistas:** `df.isna().mean().sort_values(ascending=False).head(15)`.
**Checkpoint:** crudo 2024 = (22,806, 45), 273,032 nulos en total. Columnas con más nulos: Pérdidas por disposición de activos 21,602 (94.7%), Capital emitido 21,320 (93.5%), Ganancias por disposición de activos 21,198 (92.9%), Gastos por beneficios de terminación 21,124 (92.6%), CxP vencidas > 360 días 20,457 (89.7%). Tras la limpieza: 22,804 filas (2 NIT eliminados). Mediana de edad del corte 2024: 18.34 años.
**Lectura esperada:** las subcuentas de notas casi nunca se reportan; imputarlas con 0 es correcto contablemente, pero esas variables quedan casi siempre en 0 y aportan poca señal.
**Entregable:** `fig01_nulos_origen.png`.

### Paso 4. Construcción del panel (embudo de población)
**Objetivo:** mostrar paso a paso cómo se llega a las 19,937 empresas y por qué cada filtro existe.
**Por qué:** es la defensa metodológica principal: se predicen colapsos **nuevos** y no se usa información del futuro.
**Qué hacer:**
1. Filtrar 2024 por estado legal sano; luego por `Flag_Quiebra_Patrimonial == 0`; luego cruzar con 2025 (`merge(..., on="NIT", how="inner", suffixes=("_2024", "_2025"))`).
2. Contar empresas en cada etapa y graficar el embudo (barras horizontales decrecientes con la cifra en cada barra).
3. Verificar que no entra ninguna columna de 2025 a X (regla 2.5).
**Checkpoint:** 22,804 total 2024 → 21,637 jurídicamente sanas → 20,962 además con patrimonio ≥ 0 → **19,937** presentes en 2025 (1,025 se pierden en el cruce). Ruta alternativa del informe: 21,637 → 20,483 cruzan con 2025 → se excluyen 546 con patrimonio negativo → 19,937.
**Lectura esperada:** se excluyen las empresas que ya estaban intervenidas o quebradas en 2024, para no "predecir" lo que ya ocurrió.
**Entregable:** `fig02_embudo_poblacion.png` ★.

### Paso 5. Variable objetivo y desbalance
**Objetivo:** explicar qué es una quiebra en este proyecto, de qué se compone y qué tan rara es.
**Por qué:** el desbalance explica casi todas las decisiones de modelado (métricas, OOF, umbral).
**Qué hacer:**
1. Matriz de transición `Estado actual_2024` vs `Estado actual_2025` (`pd.crosstab`) y mapa de calor anotado.
2. Construir `y` y descomponerla: solo legal, solo patrimonial, ambos.
3. Gráfico del desbalance (barras o dona) con porcentajes y el ratio.
4. Contexto transversal opcional: sobre el corte 2025 completo, tasa de crisis legal cuando se activan señales del balance (reproduce la tabla 3.2 del informe).
**Checkpoint:**
- Transición en el panel: de ACTIVA pasan a Reestructuración 22, Reorganización 107, Concordato 4 (133 casos legales).
- Composición de `y`: solo legal 116, solo patrimonial 171, ambos 17 → total **304 (1.5248%)**; patrimonial total 188, legal total 133.
- Desbalance: 19,633 sanas vs 304, **64.58 : 1**.
- Tabla transversal (corte 2025, n = 23,005): base 5.20%; patrimonio negativo 31.16% (5.99x); endeudamiento > 0.8 17.17% (3.30x); razón corriente < 1 10.18% (1.96x).
**Lectura esperada:**
- La etiqueta mezcla dos fenómenos: destrucción de patrimonio (el más frecuente) y entrada a proceso legal. Según el análisis externo que compartió el autor (no verificado en esta sesión), el componente patrimonial alcanza ROC ≈ 0.92 y el de reorganización ≈ 0.80. Verificarlo es una tarea pendiente del notebook de modelado.
- Con 1.52% de positivos, un modelo que diga "nadie quiebra" tiene 98.5% de exactitud. Por eso el accuracy no sirve y se usan recall, precisión y PR-AUC.
**Entregables:** `fig03_matriz_transicion.png`, `fig04_composicion_objetivo.png`, `fig05_desbalance.png` ★.

### Paso 6. Sesgo de supervivencia
**Objetivo:** caracterizar las 1,025 empresas sanas en 2024 que no aparecen en 2025.
**Por qué:** si desaparecen porque quebraron, son positivos que el modelo no ve. Es la limitación más importante de los datos y hay que declararla.
**Qué hacer:** comparar retenidas (19,937) vs perdidas (1,025) en % con pérdida neta, % sin ingresos, mediana de activos y mediana de edad. Barras agrupadas.
**Checkpoint:**
| Indicador 2024 | Retenidas | Perdidas |
|---|---|---|
| % con pérdida neta | 17.6% | 35.8% |
| % sin ingresos | 4.8% | 13.0% |
| Activos (mediana) | 10.6 M | 5.8 M |
| Edad (mediana) | 18.6 años | 15.9 años |
**Lectura esperada:** las perdidas son más frágiles, pero con estos datos no se sabe si quebraron, cambiaron de supervisión o no reportaron. No se etiquetan como positivos (sería inventar etiquetas). Se declara como limitación: la tasa real de quiebra podría ser mayor al 1.52%.
**Entregable:** `fig06_supervivencia.png`.

### Paso 7. Perfil de la población
**Objetivo:** describir quiénes son las 19,937 empresas.
**Por qué:** delimita el alcance de las conclusiones y muestra si hay grupos con más riesgo.
**Qué hacer:**
1. Sector: extraer la división CIIU (letra + 2 dígitos) con `.str.extract(r"^([A-Z]?\d{2})")`; top 10 por número de empresas con su tasa de quiebra y la línea de la tasa base.
2. Tamaño: histograma de `log1p(Total de activos)`.
3. Edad: histograma de `Edad_Empresa_Anios` y tasa de quiebra por tramos (por ejemplo `pd.cut` en 0–5, 5–10, 10–20, 20–40, > 40).
4. Régimen: conteo de `Punto de Entrada`.
**Checkpoint:**
- Top 10 CIIU (n, tasa): L68 inmobiliarias 3,466 (0.66%); G46 comercio al por mayor 2,819 (1.60%); G47 comercio al por menor 1,889 (1.06%); A01 agro 1,236 (0.81%); F41 construcción de edificios 920 (2.93%); F42 obras civiles 880 (2.05%); G45 vehículos 637 (1.10%); M70 consultoría 550 (1.45%); C10 alimentos 537 (1.86%); K64 servicios financieros 479 (1.25%).
- Edad mediana del panel: 18.61 años.
- `Punto de Entrada`: **100% Pymes-Individuales**.
**Lectura esperada:**
- Construcción tiene casi el doble de la tasa base; inmobiliarias menos de la mitad. Aun así, usar el sector como variable no mejoró el modelo (medido): las diferencias ya quedan capturadas por los ratios.
- Todo el panel es de un mismo régimen. Las conclusiones no se extienden a empresas NIIF Plenas. La comparación Pymes vs Plenas que sugiere el informe no aplica.
**Entregables:** `fig07_sectores.png`, `fig08_tamano_edad.png`.

### Paso 8. Univariado de los indicadores
**Objetivo:** conocer la forma de cada variable y las huellas de la limpieza.
**Por qué:** explica por qué se eligieron modelos de árboles y por qué se usan medianas.
**Qué hacer:**
1. Tabla `describe()` de los 34 indicadores continuos con percentiles 1, 25, 50, 75 y 99.
2. % de ceros por variable (efecto de NaN → 0).
3. % de filas en el mínimo o máximo del rango de `.clip()` (efecto de la winsorización).
4. Histogramas de 6 variables clave.
**Checkpoint:**
- Variables con más del 50% de ceros: `Ratio_Supervivencia_Venta_Activos` 97.6%, `Ratio_Inyeccion_Capital_Activos` 97.4%, `Ratio_Liquidacion_Activos_Fijos` 96.6%, `Ratio_Despidos_Terminacion` 96.6%, `Ratio_Deuda_Vencida_Mas_360d` 95.3%, `Proporcion_ORI_Sobre_Activos` 90.1%, `Ratio_Cartera_Perdida_360d` 86.6%, `Ratio_Morosidad_Severa` 86.1%, `Ratio_Activos_Intangibles_Humo` 76.7%, `Ratio_Cartera_Toxica` 74.0%, `Ratio_Peso_Nomina_Ingresos` 68.1%, `Ratio_Deuda_Rescate_Corto_Plazo` 50.3%.
- Acumulación en límites: `Cobertura_Intereses` 43.6% en el máximo (10) y 11.5% en el mínimo (−5); `Razon_Corriente` 16.2% en 10; `Ratio_Caja_Inmediata` 8.3% en 5; `Margen_Neto` 5.1% en cada extremo.
- `Nivel_Endeudamiento` llega como máximo a 1.00 en el panel (el rango del clip es [0, 2]), porque el filtro de patrimonio ≥ 0 implica pasivos ≤ activos.
**Lectura esperada:** distribuciones muy asimétricas, infladas en cero y con picos artificiales en los límites. Un modelo lineal sufriría; los árboles cortan por umbrales y no necesitan escalado ni normalidad.
**Entregable:** `fig09_ceros_y_limites.png`.

### Paso 9. Bivariado: qué distingue a las empresas que quiebran
**Objetivo:** el corazón del EDA. Mostrar con cifras y gráficas el perfil de la empresa que quiebra.
**Por qué:** justifica la selección de variables y es el material principal de la presentación.
**Qué hacer:**
1. Tabla por clase (y = 0 vs y = 1) con mediana, Q1 y Q3 de `Nivel_Endeudamiento`, `Margen_Neto`, `Cobertura_Intereses`, `Ratio_Caja_Inmediata`, `ROA_Operativo`, `Razon_Corriente` (`groupby(y).quantile([...])`).
2. Distribuciones por clase de esas 6 variables (densidad normalizada por clase o boxplot sin outliers), en una figura de 2 × 3.
3. Poder de separación univariado de cada variable: AUC con `roc_auc_score(y, x)`, orientada como `max(auc, 1 − auc)`. Opcional: prueba de Mann-Whitney (`scipy.stats.mannwhitneyu`) para confirmar que la diferencia no es azar. Graficar el top 15.
4. Curvas de riesgo: dividir cada variable clave en deciles (`pd.qcut(x, 10, duplicates="drop")`) y graficar la tasa de quiebra por decil con la línea de la tasa base.
**Checkpoint (medianas, sana vs quiebra):** `Nivel_Endeudamiento` 0.398 vs 0.810; `Margen_Neto` 0.042 vs −0.014; `Cobertura_Intereses` 5.956 vs 0.483; `Ratio_Caja_Inmediata` 0.245 vs 0.045; `ROA_Operativo` 0.057 vs 0.006; `Razon_Corriente` 2.375 vs 1.648; `Margen_Operacional_EBIT` 0.081 vs 0.013; `Prueba_Acida` 1.762 vs 1.119.
**Checkpoint (AUC orientada):** `Nivel_Endeudamiento` 0.819; `Margen_Neto` 0.725; `Cobertura_Intereses` 0.705; `Ratio_Caja_Inmediata` 0.695; `ROA_Operativo` 0.692; `Margen_Operacional_EBIT` 0.680.
**Lectura esperada:** la empresa que quiebra está muy endeudada, pierde dinero, no cubre sus intereses y no tiene caja. El endeudamiento sola separa bastante (AUC 0.82). Las curvas por decil muestran si el riesgo sube de forma ordenada (monótona), lo que da confianza en la señal.
**Errores comunes:** histogramas con conteos (la clase 1 no se ve); `qcut` falla en variables con muchos ceros si no se usa `duplicates="drop"`.
**Entregables:** `fig10_distribuciones_por_clase.png` ★, `fig11_ranking_auc.png`, `fig12_curvas_riesgo_deciles.png` ★.

### Paso 10. Banderas forenses
**Objetivo:** evaluar las 17 banderas `Flag_*` del panel (la 18.ª, `Flag_Quiebra_Patrimonial`, es constante en 0 por el filtro).
**Por qué:** fueron diseñadas como alertas de negocio; hay que ver si anticipan la quiebra y por qué el modelo casi no las usa.
**Qué hacer:** para cada bandera, prevalencia (% de empresas con valor 1), tasa de quiebra cuando vale 1 y lift (tasa / 1.52%). Barras horizontales del lift con una línea en 1.
**Checkpoint (lift):** `Flag_Doble_Sangria_Caja` 2.86 (prevalencia 9.0%); `Flag_Cobro_Juridico_Proveedores` 2.68 (4.7%); `Flag_Reexpresion_Contable` 2.66 (2.0%); `Flag_Default_Sin_Efectivo` 2.59 (8.3%); `Flag_Rescate_Socios_En_Rojos` 2.29 (1.1%); `Flag_Sin_Ingresos_Operacionales` 2.00 (4.8%). Por debajo de 1: `Flag_Zombi_Caja` 0.78, `Flag_Desespero_Gerencial` 0.51, `Flag_Distribucion_Utilidades` 0.39.
**Lectura esperada:**
- Varias banderas multiplican el riesgo por 2.6 a 2.9 por sí solas. Sin embargo, el modelo casi no las usaba (importancia cercana a 0) y el modelo final no incluye ninguna. La razón: son poco frecuentes y su información ya está en los ratios continuos (por ejemplo, la doble sangría de caja ya se ve en el flujo operativo y la utilidad). **Que una variable tenga señal sola no significa que aporte algo nuevo al modelo.**
- Hallazgos contraintuitivos para discutir con cautela: repartir utilidades (0.39x) es señal de salud; `Flag_Desespero_Gerencial` (venta de activos o despidos) tiene menos quiebras que el promedio, posiblemente porque lo activan empresas más grandes que reestructuran.
**Entregable:** `fig13_banderas_lift.png` ★.

### Paso 11. Señales combinadas (escalera de alarmas)
**Objetivo:** mostrar que el riesgo real es la acumulación de problemas.
**Por qué:** es la gráfica más fácil de explicar a una audiencia no técnica.
**Qué hacer:** definir 4 alarmas, contar cuántas tiene cada empresa (suma de columnas 0/1) y graficar la tasa de quiebra por número de alarmas.
- `Nivel_Endeudamiento > 0.8`
- `Margen_Neto < −0.05`
- `Cobertura_Intereses < 1`
- `Ratio_Caja_Inmediata < 0.05`
**Checkpoint:** 0 alarmas 11,667 empresas (0.47%); 1 → 4,657 (1.35%); 2 → 2,308 (2.60%); 3 → 1,081 (6.48%); 4 → 224 (25.00%). Con 3 o 4 alarmas: 1,305 empresas, 9.7%.
**Lectura esperada:** el riesgo crece de forma ordenada; con las 4 alarmas, 1 de cada 4 empresas quiebra (16 veces la base). Nota honesta: como variable del modelo esta suma resultó redundante (los árboles ya combinan condiciones solos). Su valor es explicativo.
**Entregable:** `fig14_escalera_alarmas.png` ★.

### Paso 12. Correlaciones
**Objetivo:** medir la redundancia entre variables.
**Por qué:** sustenta la elección de árboles (toleran variables correlacionadas) y la poda de variables.
**Qué hacer:** matriz de Spearman (`df.corr(method="spearman")`) de los indicadores continuos; mapa de calor; lista de pares con |rho| ≥ 0.8.
**Por qué Spearman y no Pearson:** trabaja con rangos, así que no le afectan la asimetría, los ceros ni los límites del clip.
**Checkpoint:** solo 4 pares con |rho| ≥ 0.8 entre los 34 continuos base: `Razon_Corriente`–`Prueba_Acida` 0.905; `Ratio_Supervivencia_Venta_Activos`–`Ratio_Liquidacion_Activos_Fijos` 0.832; `Ratio_Calidad_Ganancias`–`Ratio_Cobertura_Efectivo_Inmediata` 0.806; `Margen_Operacional_EBIT`–`Margen_Neto` 0.804.
**Lectura esperada:** las variables base son poco redundantes. La redundancia aparece con las variables construidas (Paso 13), que miden casi todas el eje patrimonial.
**Entregable:** `fig15_correlacion_spearman.png`.

### Paso 13. Variables construidas en la Fase 5
**Objetivo:** mostrar qué información nueva aportaron las 16 variables construidas del modelo final.
**Por qué:** conecta el EDA con el feature engineering y justifica las variables más importantes del modelo.
**Qué hacer:**
1. Construir las 16 variables con las fórmulas del Anexo A (mismas que el script de modelado). Deuda técnica: estas fórmulas quedan duplicadas entre el notebook y el script; al reorganizar el repo deben pasar a un módulo compartido (`src/features.py`).
2. Medianas por clase y AUC orientada, comparadas con las variables base.
3. Distribución por clase de `Ratio_Patrimonio_Inercial_Sobre_Activos`.
4. Correlación de Spearman entre las construidas y las base, para mostrar la redundancia.
5. Opcional: incluir las variables evaluadas y descartadas (bloques B a E) para ilustrar que una AUC alta no garantiza aporte.
**Checkpoint:** `ROE` mediana 0.057 (sanas) vs −0.028 (quiebra). Poder de separación de candidatas medidas: `Deuda_Neta_Sobre_Patrimonio` AUC 0.829 (bloque D, descartada), `Patrimonio_Depurado_Sobre_Activos` 0.821, `Patrimonio_Tangible_Sobre_Activos` 0.819. Importancia por ganancia en el modelo final (entrenado en todo el panel): `Tasa_Consumo_Patrimonio` 13.2%, `Ratio_Patrimonio_Inercial_Sobre_Activos` 12.4%, `Patrimonio_Depurado_Sobre_Activos` 8.4%, `Colchon_Patrimonio_Sobre_Pasivos` 7.0%, `Patrimonio_Tangible_Sobre_Activos` 5.8%, `Log_Patrimonio` 4.3%, `Ratio_Caja_Inmediata` 4.2%, `ROA_Neto` 3.8%. Las 6 primeras son variables construidas. Con modelos anteriores (con `class_weight`) la importancia se concentraba en `Ratio_Patrimonio_Inercial_Sobre_Activos` (≈ 25%); la importancia cambia según la configuración del modelo, por eso se cita la del modelo final.
**Lectura esperada:** las variables que dividen entre patrimonio (eje que los ratios base cubrían poco) traen señal nueva; por eso subieron el desempeño. Varias tienen AUC alta pero se descartaron porque repetían información ya presente. Lección: **importancia alta o AUC alta no significan aporte; lo prueba comparar el modelo con y sin la variable en OOF.**
**Entregable:** `fig16_variables_construidas.png` ★.

### Paso 14. Síntesis y puente al modelado
**Objetivo:** cerrar el EDA con los hallazgos y lo que implican para el modelo.
**Qué hacer:** celda Markdown con la tabla siguiente, completada con las cifras propias, más limitaciones y preguntas abiertas.

| Hallazgo del EDA | Decisión de modelado |
|---|---|
| Evento raro: 1.52%, 64.58 : 1 | No usar accuracy; usar recall, precisión y PR-AUC; priorizar recall. |
| Test con 61 positivos | Decidir con OOF de 5 pliegues. |
| Distribuciones asimétricas, ceros y límites del clip | Modelos de árboles (LightGBM), sin escalado. |
| Señal concentrada en endeudamiento y patrimonio | Feature engineering en el eje patrimonial; las 6 variables más importantes del modelo final son construidas. |
| Banderas con lift pero poco frecuentes y redundantes | No aportan al modelo; el modelo final no usa ninguna. |
| Baja colinealidad base, más alta en las construidas | Árboles toleran la redundancia; poda medida en OOF. |
| Diferencias moderadas por sector | El sector como variable no mejoró el modelo. |
| La etiqueta mezcla patrimonio negativo y proceso legal | Reportar métricas por componente. |
| 1,025 empresas desaparecen (más frágiles) | Limitación declarada: sesgo de supervivencia. |
| Con pesos de clase las probabilidades se inflan | Modelo sin pesos, probabilidades calibradas. |

**Limitaciones a declarar:** una sola cohorte (2024 → 2025); solo Pymes individuales; sesgo de supervivencia; `Estado actual` es una foto al momento de la descarga; sesgo optimista leve por explorar y evaluar sobre el mismo panel.

### Paso 15. Cierre técnico y publicación
**Qué hacer:**
1. Reiniciar el kernel y ejecutar todo (Restart → Run All). Si algo falla, el notebook no es reproducible.
2. Verificar que las 16 figuras estén en `reports/figures/`.
3. Guardar el notebook **con las salidas** (GitHub muestra las gráficas porque quedan guardadas dentro del `.ipynb`).
4. Hacer commit y push; abrir el notebook en GitHub y confirmar que se ven las gráficas.
**Checkpoint:** el notebook corre de principio a fin sin errores y en GitHub se ven todas las figuras.

---

## 7. Bitácora de hallazgos (completar durante el trabajo)

| Paso | Hallazgo (con cifra) | Figura | Implicación |
|---|---|---|---|
| | | | |

---

## 8. Seguimiento del avance

- [ ] Paso 0. Preparación del entorno
- [ ] Paso 1. Título, objetivo y preguntas
- [ ] Paso 2. Carga y auditoría
- [ ] Paso 3. Calidad de los datos de origen
- [ ] Paso 4. Embudo de población
- [ ] Paso 5. Variable objetivo y desbalance
- [ ] Paso 6. Sesgo de supervivencia
- [ ] Paso 7. Perfil de la población
- [ ] Paso 8. Univariado
- [ ] Paso 9. Bivariado
- [ ] Paso 10. Banderas forenses
- [ ] Paso 11. Señales combinadas
- [ ] Paso 12. Correlaciones
- [ ] Paso 13. Variables construidas
- [ ] Paso 14. Síntesis
- [ ] Paso 15. Cierre y publicación

---

## 9. Después del EDA: hoja de ruta (recomendaciones del profesor)

### 9.1 Estructura de carpetas propuesta (inspirada en `ML-EAFIT/Sanghelios`)
```
SIIS/
├── README.md
├── requirements.txt
├── .gitignore
├── data/
│   ├── raw/          # Excel originales del SIIS (hoy en SIIS/)
│   ├── interim/      # df_maestro_crudo*, df_maestro_limpio*
│   └── processed/    # df_maestro_con_ratios*
├── notebooks/
│   ├── 01_EDA_insolvencia.ipynb
│   └── 02_modelo_predictivo.ipynb
├── src/
│   ├── data_pipeline/   # script_uno*, script_dos_limpieza*, script_tres_ratios*
│   ├── features.py      # fórmulas del Anexo A (una sola fuente)
│   └── train.py         # versión limpia de script_cuatro_modelo.py
├── models/            # modelo entrenado (.joblib)
├── reports/
│   └── figures/       # figuras del EDA y del modelo
└── docs/              # este plan, informe de preparación, diccionario de datos
```
Al mover los scripts hay que actualizar sus rutas de lectura y escritura de `.pkl`.

### 9.2 Orden sugerido
1. EDA (este plan).
2. Reorganizar el repositorio (9.1) y cambiar la constante de ruta del notebook.
3. Notebook de modelado `02_modelo_predictivo.ipynb`: migrar el script actual con OOF, tabla de umbrales, calibración, importancia y SHAP.
4. Pendientes de producto: elegir umbral y bandas de riesgo; guardar el modelo; función de predicción para una empresa nueva; revisar el manejo de datos faltantes (hoy `division_segura` reemplaza faltantes por valores por defecto, mientras que LightGBM podría recibir NaN); SHAP.
5. README: problema, datos, metodología, resultados, cómo reproducir, estructura, limitaciones.
6. Presentación con las figuras ★.

---

## Anexo A. Variables del modelo final

### A.1 Base (32 variables)
Rango `Flag_Reexpresion_Contable_2024` a `Flag_Desespero_Gerencial_2024` más `Edad_Empresa_Anios_2024` (52 columnas) menos 20 columnas de `columnas_eliminar` (todas con sufijo `_2024`):
- Las 18 banderas `Flag_*` (incluida `Flag_Quiebra_Patrimonial`, constante en 0).
- `Ratio_Supervivencia_Venta_Activos` y `Ratio_Inyeccion_Capital_Activos` (97% de ceros, sin poder de separación).

Quedan 31 ratios continuos más la edad = 32.

### A.2 Función de división protegida
`division_segura(num, den, defecto, li, ls)`: si `den > 0` devuelve `num / den`; en otro caso `defecto`; los NaN pasan a `defecto`; el resultado se acota a `[li, ls]`.

### A.3 Variables construidas (16 en X). Todas con columnas `_2024`
`Flag_Colapso_Patrimonial_Inercial` se calcula en el script, pero su línea de mudanza a X está comentada (importancia 0). Total en X: 32 + 16 = **48 variables**. Los bloques B, C, D y E también se calculan en el script, pero no entran a X.
| Bloque | Variable | Fórmula | Defecto | Rango |
|---|---|---|---|---|
| 1 | `ROE` | utilidad / patrimonio | −2 | [−2, 2] |
| 1 | `ROA_Neto` | utilidad / activos | −1 | [−1, 1] |
| 1 | `Colchon_Patrimonio_Sobre_Pasivos` | patrimonio / pasivos | 5 | [0, 5] |
| 1 | `Ratio_Patrimonio_Inercial_Sobre_Activos` | (patrimonio + utilidad) / activos | −1 | [−1, 1] |
| 1 | `Tasa_Consumo_Patrimonio` | max(0, −utilidad) / patrimonio | 5 | [0, 5] |
| 2 | `Tasa_Agotamiento_Efectivo` | max(0, −flujo operativo) / efectivo | 5 | [0, 5] |
| 2 | `Concentracion_Deuda_Corto_Plazo` | pasivos corrientes / pasivos | 0 | [0, 1] |
| 2 | `Impacto_Intereses_Sobre_Patrimonio` | costos financieros / patrimonio | 2 | [0, 2] |
| 2 | `Tasa_Costo_Implicito_Deuda` | costos financieros / pasivos | 0 | [0, 1] |
| 2 | `Rotacion_Activos_Totales` | ingresos / activos | 0 | [0, 10] |
| 2 | `Peso_Mora_Proveedores_En_Patrimonio` | CxP total vencidas / patrimonio | 5 | [0, 5] |
| 2 | `Deficit_Corriente_Sobre_Patrimonio` | max(0, pasivos corrientes − activos corrientes) / patrimonio | 5 | [0, 5] |
| 2 | `Log_Activos` | log1p(max(0, activos)) | n/a | n/a |
| 2 | `Log_Patrimonio` | log1p(max(0, patrimonio)) | n/a | n/a |
| A | `Patrimonio_Tangible_Sobre_Activos` | (patrimonio − intangibles) / activos | −1 | [−1, 1] |
| A | `Patrimonio_Depurado_Sobre_Activos` | (patrimonio − intangibles − CxC vencidas > 360 d) / activos | −1 | [−1, 1] |

Columnas de origen (añadir `_2024` tras el merge): `Ganancia (pérdida) (ProfitLoss)`, `Patrimonio total (Equity)`, `Total de activos (Assets)`, `Total pasivos (Liabilities)`, `Pasivos corrientes totales (CurrentLiabilities)`, `Activos corrientes totales (CurrentAssets)`, `Efectivo y equivalentes al efectivo (CashAndCashEquivalents)`, `Flujos de efectivo netos procedentes de (utilizados en) actividades de operación (CashFlowsFromUsedInOperatingActivities)`, `Costos financieros (FinanceCosts)`, `Ingresos de actividades ordinarias (Revenue)`, `Total obligaciones vencidas [miembro] (CxPTotalObligacionesVencidasMiembro)`, `Activos intangibles distintos de la plusvalía (IntangibleAssetsOtherThanGoodwill)`, `Valor vencidas de mas de 360 días [miembro] (CxCVencidasMasDeTrescientossesentaDiasMiembro)`.

---

## Anexo B. Configuración y resultados del modelo final

### B.1 LightGBM (sin `class_weight` ni `scale_pos_weight`)
`learning_rate=0.018, n_estimators=550, num_leaves=30, max_depth=6, min_child_samples=26, subsample=0.97, subsample_freq=1, colsample_bytree=0.57, reg_lambda=0.73, reg_alpha=0.08, min_split_gain=0.45, path_smooth=13.8, extra_trees=True, max_bin=127, random_state=42, verbose=-1`.

### B.2 Evaluación
`cross_val_predict` con `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` y `method="predict_proba"`, sobre las 19,937 empresas y las 48 variables. Reproducido el 2026-12-07 con el script de `main`.

| Métrica (OOF) | Valor |
|---|---|
| ROC-AUC | 0.871 (0.872 ± 0.004 con 5 semillas) |
| PR-AUC | 0.259 |
| Corte 0.10: TP / FN / FP / TN | 114 / 190 / 369 / 19,264 |
| Recall / precisión / F1 | 0.375 / 0.236 / 0.29 |

Evolución: modelo inicial (RandomForest con pesos) recall OOF ≈ 0.26 → modelo final 0.375, con el mismo corte 0.10.

### B.3 Umbrales y calibración del modelo final (OOF)

| Umbral | Recall | Precisión | Empresas marcadas |
|---|---|---|---|
| 0.30 | 18.4% (56) | 44.8% | 125 |
| 0.20 | 27.6% (84) | 36.8% | 228 |
| 0.15 | 32.6% (99) | 31.2% | 317 |
| 0.10 | 37.5% (114) | 23.6% | 483 |
| 0.08 | 42.4% (129) | 20.9% | 618 |
| 0.05 | 49.3% (150) | 14.3% | 1,050 |
| 0.03 | 62.5% (190) | 10.3% | 1,839 |

| Probabilidad predicha | Empresas | Probabilidad media | Tasa real |
|---|---|---|---|
| 0 – 1% | 14,513 | 0.4% | 0.3% |
| 1 – 2% | 2,610 | 1.4% | 1.5% |
| 2 – 5% | 1,764 | 3.1% | 3.7% |
| 5 – 10% | 567 | 6.8% | 6.3% |
| 10 – 30% | 358 | 16.8% | 16.2% |
| ≥ 30% | 125 | 45.1% | 44.8% |

El modelo está calibrado: la probabilidad media de cada tramo coincide con la tasa real. El umbral definitivo está pendiente (fase de producto).

---

## Anexo C. Texto para retomar en otra conversación

> Estoy construyendo el EDA de mi proyecto de predicción de insolvencia (SIIS 2024 → 2025). El plan completo está en `docs/PLAN_EDA.md` del repositorio `IvanSoto20/SIIS` (rama `main`). Léelo antes de responder, sobre todo las secciones 1 a 3. Voy en el Paso [N]. Trabaja en modo profesor: explícame qué hacer y por qué, yo escribo el código. Sé honesto si algo está mal y verifica las cifras con los checkpoints del plan. Este es mi código o mi salida más reciente: [pegar].

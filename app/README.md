# Semáforo de insolvencia · app web

Web app que consume el modelo LightGBM del proyecto SIIS. Se elige una empresa del dataset (19.937 pymes), se ejecuta
el modelo y se muestra: semáforo (verde/rojo con corte 0,10), probabilidad, contribución SHAP de cada una de las 48
variables, contraste con el resultado real de 2025 y la probabilidad por validación cruzada.
La predicción es un flujo de 4 pasos (empresa → verificar → modelo → resultado) guiado desde el menú lateral; el resultado se explora en pestañas y un cajón de detalle por variable.
Ninguna predicción se conoce antes de pulsar «Predecir»: el servidor solo calcula el resultado al recibir `POST /api/predict`.
Los casos predichos se guardan en un historial en el `localStorage` del navegador (máx. 50), sin base de datos.

- **Frontend:** Vite + React (`src/`).
- **Backend:** Express (`server/app.js`), expuesto en Vercel como función serverless (`api/index.js`).
- **Modelo:** el backend evalúa los árboles de LightGBM y calcula TreeSHAP en JavaScript (`server/lightgbm.js`).
  No hace falta Python en producción. Las pruebas comparan las 19.937 probabilidades y los valores SHAP contra LightGBM.

## Regenerar los datos del modelo

Los archivos de `server/data/` salen de `src/05_exportar_app.py`, que ejecuta `src/04_modelo.py`, entrena el modelo con
todo el panel y exporta árboles, dataset del dashboard y métricas. Desde la raíz del repo:

```bash
python -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python src/05_exportar_app.py
```

## Mi empresa (datos propios)

La vista **Mi empresa** recibe los estados financieros del usuario (encuesta, pegado desde Excel o CSV) y los pasa por la misma
secuencia que el dataset: limpieza → ratios → modelo. Solo 9 cuentas son obligatorias; las fechas son opcionales
(sin fecha de constitución se usa la edad mediana del panel, igual que `02_limpieza_2024.py`).

En producción corre en Node (`server/pipeline.js`), un port de `02_limpieza_2024.py`, `03_ratios_2024.py` y los ratios de
`04_modelo.py`. `server/test/pipeline.test.js` lo compara contra lo que producen los scripts reales en 2.617 empresas
(fixture generada con `src/06_fixture_pipeline.py`). Si cambias una regla en los scripts, regenera la fixture.
Los datos no se guardan en el servidor.

El ejemplo ficticio (`public/ejemplos/ejemplo-empresa-riesgo-alto.csv` y `.xlsx`) sale de `src/07_ejemplo_empresa_ficticia.py`.

## Desarrollo local

```bash
cd app
npm install
npm run dev      # API en :3001 y Vite en http://localhost:5173
npm test         # paridad con LightGBM + pruebas de la API
npm run build && npm start   # simula producción en http://localhost:3001
```

## Despliegue en Vercel

1. Importar el repositorio en Vercel y fijar **Root Directory = `app`**. El resto (framework Vite, `dist`, rewrites y
   `includeFiles` de los datos) está en `vercel.json`.
2. O desde la terminal: `cd app && npx vercel --prod`.

No requiere variables de entorno.

## API

| Método | Ruta | Descripción |
|---|---|---|
| GET | `/api/meta` | Variables, métricas de validación cruzada, umbrales, calibración |
| GET | `/api/empresas?q=` | Búsqueda por razón social o NIT |
| GET | `/api/empresas/:nit` | Datos descriptivos de la empresa |
| GET | `/api/ejemplo` | Empresa al azar |
| POST | `/api/predict` `{ "nit": "..." }` | Predicción completa |
| POST | `/api/propia/predecir` | Empresa propia: datos crudos → pipeline → modelo |
| GET | `/api/propia/campos` | Catálogo de campos del formulario |

## Nota de interpretación

El modelo de la app se entrena con todo el panel, así que las empresas mostradas hicieron parte del entrenamiento. Por eso
la respuesta incluye `probabilidad_validacion_cruzada` (modelo que no vio a la empresa), que es la lectura honesta del desempeño.

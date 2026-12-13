// Carga (una vez por instancia) el modelo y el dataset del dashboard exportados por
// src/05_exportar_app.py, y expone las consultas que usa la API.
import fs from 'node:fs';
import zlib from 'node:zlib';
import { contribuciones, logit, valorBase } from './lightgbm.js';
import { advertencias, validarEntrada, variablesDelModelo } from './pipeline.js';

const leerJson = (nombre, gz) => {
  const buf = fs.readFileSync(new URL(`./data/${nombre}`, import.meta.url));
  return JSON.parse(gz ? zlib.gunzipSync(buf).toString('utf8') : buf.toString('utf8'));
};

const normalizar = (s) =>
  s.normalize('NFD').replace(/[\u0300-\u036f]/g, '').toLowerCase().replace(/[^a-z0-9 ]+/g, ' ').replace(/\s+/g, ' ').trim();

const sigmoide = (z) => 1 / (1 + Math.exp(-z));

// Posicion del primer elemento > v en un arreglo ordenado ascendente
function limiteSuperior(ordenado, v) {
  let lo = 0;
  let hi = ordenado.length;
  while (lo < hi) {
    const mid = (lo + hi) >> 1;
    if (ordenado[mid] <= v) lo = mid + 1;
    else hi = mid;
  }
  return lo;
}

function cargar() {
  const modelo = leerJson('modelo.json.gz', true);
  const emp = leerJson('empresas.json.gz', true);
  const meta = leerJson('meta.json', false);

  const nVar = modelo.features.length;
  const n = emp.n;

  // Columnas ordenadas para calcular percentiles de cada variable dentro del panel
  const columnasOrdenadas = modelo.features.map((_, j) => {
    const col = new Float64Array(n);
    for (let i = 0; i < n; i++) col[i] = emp.x[i][j];
    return col.sort();
  });
  // Anonimas y ordenadas: solo permiten calcular el percentil. La probabilidad de cada empresa solo existe al predecir.
  const probOrdenadas = Float64Array.from(leerJson('panel_probabilidades.json.gz', true));

  const indicePorNit = new Map(emp.nit.map((nit, i) => [nit, i]));
  const nombresNorm = emp.razon_social.map(normalizar);

  const variablesPorNombre = new Map(meta.variables.map((v, j) => [v.nombre, { ...v, indice: j }]));
  return { modelo, emp, meta, nVar, n, columnasOrdenadas, probOrdenadas, indicePorNit, nombresNorm, variablesPorNombre };
}

let almacen = null;
export const datos = () => (almacen ??= cargar());

// ---------------------------------------------------------------- consultas

export function resumenEmpresa(i) {
  const { emp } = datos();
  return { nit: emp.nit[i], razon_social: emp.razon_social[i], ciiu: emp.ciiu[i] };
}

export function perfilEmpresa(i) {
  const { emp } = datos();
  return {
    nit: emp.nit[i],
    razon_social: emp.razon_social[i],
    ciiu: emp.ciiu[i],
    estado_actual: emp.estado_actual[i],
    punto_entrada: emp.punto_entrada[i],
    concepto_revisor_fiscal: emp.concepto_revisor_fiscal[i],
    estados_reexpresados: emp.estados_reexpresados[i],
    distribuyo_utilidades: emp.distribuyo_utilidades[i],
  };
}

export function buscar(texto, limite = 20) {
  const { emp, nombresNorm, n } = datos();
  const q = normalizar(String(texto));
  if (q.length < 2) return { total: 0, resultados: [] };
  const soloDigitos = /^\d+$/.test(q.replace(/ /g, ''));
  const qNit = q.replace(/ /g, '');
  const tokens = q.split(' ');
  const exactos = [];
  const otros = [];
  for (let i = 0; i < n; i++) {
    if (soloDigitos) {
      const nit = emp.nit[i];
      if (nit === qNit) exactos.push(i);
      else if (nit.startsWith(qNit)) otros.push(i);
    } else if (tokens.every((t) => nombresNorm[i].includes(t))) {
      (nombresNorm[i].startsWith(q) ? exactos : otros).push(i);
    }
  }
  const todos = exactos.concat(otros);
  return { total: todos.length, resultados: todos.slice(0, limite).map(resumenEmpresa) };
}

export function indicePorNit(nit) {
  return datos().indicePorNit.get(nit);
}

/** Empresa al azar. No se conoce ni se usa ninguna prediccion previa. */
export function empresaAlAzar() {
  return resumenEmpresa(Math.floor(Math.random() * datos().n));
}

/**
 * Evalúa el modelo sobre un vector de variables (en el orden de modelo.features) y arma la respuesta completa.
 * La comparten las empresas del dataset y las empresas propias; solo cambian el perfil y la verificación.
 */
function construirRespuesta(x, empresa, verificacion, extra = {}) {
  const { modelo, meta, nVar, n, columnasOrdenadas, probOrdenadas } = datos();
  const z = logit(modelo, x);
  const probabilidad = sigmoide(z);
  const phi = contribuciones(modelo, x);
  const base = meta.valor_base_logit;
  const corte = meta.corte;

  const variables = meta.variables.map((v, j) => {
    const valor = x[j];
    return {
      nombre: v.nombre,
      etiqueta: v.etiqueta,
      grupo: v.grupo,
      formato: v.formato,
      valor,
      percentil: (100 * limiteSuperior(columnasOrdenadas[j], valor)) / n,
      mediana_panel: v.estadisticas.mediana,
      contribucion: phi[j],
      efecto: Math.abs(phi[j]) < 0.005 ? 'neutro' : phi[j] > 0 ? 'sube' : 'baja',
    };
  });
  variables.sort((a, b) => Math.abs(b.contribucion) - Math.abs(a.contribucion));

  const tramo = meta.calibracion.find((t) => probabilidad >= t.desde && probabilidad < t.hasta + (t.hasta >= 1 ? 1e-9 : 0));
  const menores = limiteSuperior(probOrdenadas, probabilidad - 1e-15);

  return {
    empresa,
    prediccion: {
      probabilidad,
      corte,
      semaforo: probabilidad >= corte ? 'rojo' : 'verde',
      veces_tasa_base: probabilidad / meta.tasa_base,
      tasa_base: meta.tasa_base,
      percentil_riesgo: (100 * menores) / n,
      tramo_historico: tramo
        ? { desde: tramo.desde, hasta: tramo.hasta, empresas: tramo.empresas, quiebras: tramo.quiebras, tasa_real: tramo.tasa_real }
        : null,
    },
    explicacion: {
      logit: z,
      valor_base_logit: base,
      probabilidad_base: sigmoide(base),
      suma_contribuciones: phi.reduce((s, v) => s + v, 0),
      variables,
    },
    verificacion,
    modelo: {
      tipo: 'LightGBM (clasificador binario)',
      arboles: meta.n_arboles,
      variables: nVar,
      anio_datos: 2024,
      anio_objetivo: 2025,
    },
    ...extra,
  };
}

/** Empresa del dataset: variables ya calculadas por los scripts + contraste con lo que pasó en 2025. */
export function predecir(i) {
  const { emp, meta } = datos();
  return construirRespuesta(emp.x[i], perfilEmpresa(i), {
    probabilidad_validacion_cruzada: emp.prob_oof[i],
    semaforo_validacion_cruzada: emp.prob_oof[i] >= meta.corte ? 'rojo' : 'verde',
    resultado_real_2025: {
      quiebra: emp.quiebra_2025[i] === 1,
      estado_2025: emp.estado_2025[i],
      patrimonio_negativo: emp.patrimonio_negativo_2025[i] === 1,
      proceso_legal: emp.proceso_legal_2025[i] === 1,
    },
  });
}

/**
 * Empresa propia: datos crudos -> limpieza (02) -> ratios (03 y 04) -> modelo.
 * No se guarda nada: la solicitud se procesa en memoria y se responde.
 */
export function predecirPropia(cuerpo) {
  const { modelo } = datos();
  const { entrada, identidad, unidad } = validarEntrada(cuerpo);
  const { x, limpio, ajustes } = variablesDelModelo(entrada, modelo.features);
  const empresa = {
    nit: identidad.nit ?? 'sin NIT',
    razon_social: identidad.razon_social,
    ciiu: identidad.ciiu ?? 'No indicado',
    estado_actual: 'ACTIVA',
    punto_entrada: 'Ingreso manual',
    concepto_revisor_fiscal: limpio.revisor,
    estados_reexpresados: limpio.reexpresados,
    distribuyo_utilidades: limpio.distribuyo_utilidades,
  };
  return construirRespuesta(x, empresa, null, {
    origen: 'propia',
    pipeline: {
      unidad,
      fecha_corte: entrada.fecha_corte,
      edad_anios: limpio.edad,
      entradas: entrada.valores, // en miles de pesos, tal como los recibe el modelo
      limpios: limpio.valores,
      ajustes,
      advertencias: advertencias(entrada, limpio, ajustes),
    },
  });
}

export { valorBase };

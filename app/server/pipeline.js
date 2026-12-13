// Pipeline de datos propios: crudo -> limpieza -> ratios -> variables del modelo.
//
// Es la misma secuencia que siguen las empresas del dataset, escrita en JavaScript porque en Vercel no hay Python:
//   limpiar()  = src/02_limpieza_2024.py
//   ratios03() = src/03_ratios_2024.py   (indicadores continuos)
//   ratios04() = src/04_modelo.py        (ratios adicionales del modelo)
// La prueba server/test/pipeline.test.js compara cada etapa contra lo que producen esos scripts (golden_pipeline.json.gz).
// Si cambias una regla en los scripts, regenera la fixture con src/06_fixture_pipeline.py y revisa esa prueba.
import fs from 'node:fs';

const leer = (ruta) => JSON.parse(fs.readFileSync(new URL(ruta, import.meta.url), 'utf8'));
const CATALOGO = leer('../shared/campos.json');
export const CAMPOS = CATALOGO.campos;
export const SECCIONES = CATALOGO.secciones;
const { mediana_edad: MEDIANA_EDAD } = leer('./data/constantes.json');

export const REQUERIDOS = CAMPOS.filter((c) => c.requerido).map((c) => c.id);
export const REVISORES = [
  '03. LIMPIO',
  '02. CON SALVEDAD',
  '04. NEGATIVO',
  '01. ABSTENCIÓN DE OPINIÓN',
  '00. NO APLICA / SIN OBLIGACIÓN',
];

const error400 = (mensaje, extra = {}) => Object.assign(new Error(mensaje), { status: 400, publico: true, ...extra });
const nulo = (v) => v === null || v === undefined || Number.isNaN(v);
const clip = (v, lo, hi) => Math.min(Math.max(v, lo), hi);
const MS_DIA = 86400000;

// ---------------------------------------------------------------- fechas (paso 1 de 02_limpieza)

// Correcciones de errores de digitación del script 02, aplicadas en el mismo orden
const CORRECCIONES_FECHA = [
  [/^119/, '199'], [/^020/, '200'], [/^021/, '201'], [/^0189/, '1989'],
  [/^0199/, '1999'], [/^0997/, '1997'], [/^0015/, '2015'], [/^0986/, '1986'],
];

/** AAAA-MM-DD -> milisegundos UTC, o null si no es una fecha válida (equivale a NaT de pandas con errors='coerce'). */
function parsearFecha(texto) {
  if (nulo(texto)) return null;
  const m = /^(\d{4})-(\d{2})-(\d{2})(?:[ T].*)?$/.exec(String(texto).trim());
  if (!m) return null;
  const [anio, mes, dia] = [Number(m[1]), Number(m[2]), Number(m[3])];
  const ms = Date.UTC(anio, mes - 1, dia);
  const d = new Date(ms);
  return d.getUTCFullYear() === anio && d.getUTCMonth() === mes - 1 && d.getUTCDate() === dia ? ms : null;
}

// ---------------------------------------------------------------- 02: limpieza

/**
 * Limpia una empresa. `entrada.valores` está en MILES de pesos (la unidad del SIIS); los vacíos son null.
 * Devuelve { limpio, ajustes }: `ajustes` documenta cada regla que cambió algo, para mostrarla al usuario.
 */
export function limpiar(entrada) {
  const v = { ...Object.fromEntries(CAMPOS.map((c) => [c.id, entrada.valores?.[c.id] ?? null])) };
  const ajustes = [];

  // Paso 1: fecha de constitución y edad
  let texto = nulo(entrada.fecha_constitucion) ? 'nan' : String(entrada.fecha_constitucion).trim();
  for (const [patron, reemplazo] of CORRECCIONES_FECHA) texto = texto.replace(patron, reemplazo);
  let constitucion = parsearFecha(texto);
  if (constitucion !== null) {
    const anio = new Date(constitucion).getUTCFullYear();
    if (anio < 1900 || anio > 2025) constitucion = null;
  }
  const corte = parsearFecha(entrada.fecha_corte);
  let edad = constitucion !== null && corte !== null ? Math.floor((corte - constitucion) / MS_DIA) / 365.25 : null;
  if (edad === null) {
    edad = MEDIANA_EDAD;
    ajustes.push({ codigo: 'edad_imputada', despues: MEDIANA_EDAD });
  }

  // Paso 1.4: categóricas de la carátula
  const revisor = nulo(entrada.revisor) ? '00. NO APLICA / SIN OBLIGACIÓN' : entrada.revisor;
  const reexpresados = nulo(entrada.reexpresados) ? 'NO' : entrada.reexpresados;
  const distribuyo = nulo(entrada.distribuyo_utilidades) ? 'NO' : entrada.distribuyo_utilidades;

  // Paso 2.0: sin las cuentas estructurales la empresa no se puede evaluar (el script las elimina)
  const faltan = REQUERIDOS.filter((id) => nulo(v[id]));
  if (faltan.length > 0) throw error400('Faltan datos obligatorios', { faltan });

  // Pasos 2 a 7: los vacíos significan "sin saldo" y se imputan con 0
  const aCero = [
    'pasivos_corrientes', 'inventarios', 'cxc_corrientes', 'intangibles', 'impuestos_corrientes', 'otros_pasivos_financieros_corrientes',
    'costo_ventas', 'costos_financieros', 'gastos_administracion', 'gastos_ventas', 'impuesto_renta', 'otros_ingresos',
    'flujo_operacion', 'flujo_inversion', 'flujo_financiacion',
    'cxc_total', 'cxc_vencidas', 'cxc_vencidas_360',
    'cxp_vencidas', 'cxp_vencidas_360',
    'ganancia_venta_activos', 'perdida_venta_activos', 'gasto_terminacion', 'gasto_empleados',
  ];
  const imputados = [];
  // Paso 4: sin resultado integral (ORI) su valor es la ganancia neta
  if (nulo(v.resultado_integral)) {
    v.resultado_integral = v.ganancia_neta;
    imputados.push('resultado_integral');
  }
  for (const id of aCero) {
    if (nulo(v[id])) {
      v[id] = 0;
      imputados.push(id);
    }
  }
  if (imputados.length > 0) ajustes.push({ codigo: 'imputado_cero', campos: imputados });

  // Paso 8: "tres ceros de más" en obligaciones vencidas (digitadas en pesos y no en miles) y topes lógicos
  if (v.pasivos_corrientes > 0 && v.cxp_vencidas > v.pasivos_corrientes * 50) {
    ajustes.push({ codigo: 'escala_cxp', campos: ['cxp_vencidas', 'cxp_vencidas_360'], antes: v.cxp_vencidas, despues: v.cxp_vencidas / 1000 });
    v.cxp_vencidas /= 1000;
    v.cxp_vencidas_360 /= 1000;
  }
  const cxpAntes = [v.cxp_vencidas, v.cxp_vencidas_360];
  v.cxp_vencidas = Math.min(v.cxp_vencidas, v.pasivos_corrientes);
  v.cxp_vencidas_360 = Math.min(v.cxp_vencidas_360, v.cxp_vencidas);
  if (v.cxp_vencidas !== cxpAntes[0] || v.cxp_vencidas_360 !== cxpAntes[1]) {
    ajustes.push({ codigo: 'tope_cxp', campos: ['cxp_vencidas', 'cxp_vencidas_360'], antes: cxpAntes[0], despues: v.cxp_vencidas });
  }

  // Paso 9: venta de activos y nómina
  if (v.ganancia_venta_activos < 0) {
    v.perdida_venta_activos = Math.abs(v.perdida_venta_activos) + Math.abs(v.ganancia_venta_activos);
    ajustes.push({ codigo: 'ganancia_negativa_reclasificada', campos: ['ganancia_venta_activos', 'perdida_venta_activos'] });
  }
  v.ganancia_venta_activos = Math.max(v.ganancia_venta_activos, 0);
  v.perdida_venta_activos = Math.abs(v.perdida_venta_activos);
  v.gasto_empleados = Math.abs(v.gasto_empleados);
  v.gasto_terminacion = Math.abs(v.gasto_terminacion);
  if (v.activos_totales > 0 && v.ganancia_venta_activos > v.activos_totales * 10) {
    ajustes.push({ codigo: 'escala_venta_activos', campos: ['ganancia_venta_activos'], antes: v.ganancia_venta_activos, despues: v.ganancia_venta_activos / 1000 });
    v.ganancia_venta_activos /= 1000;
  }
  v.ganancia_venta_activos = Math.min(v.ganancia_venta_activos, v.activos_totales);
  v.perdida_venta_activos = Math.min(v.perdida_venta_activos, v.activos_totales);
  const gastosTotales = v.costo_ventas + v.gastos_administracion + v.gastos_ventas;
  if (gastosTotales > 0 && v.gasto_empleados > gastosTotales * 10) {
    ajustes.push({ codigo: 'escala_nomina', campos: ['gasto_empleados', 'gasto_terminacion'], antes: v.gasto_empleados, despues: v.gasto_empleados / 1000 });
    v.gasto_empleados /= 1000;
    v.gasto_terminacion /= 1000;
  }
  v.gasto_empleados = Math.max(v.gasto_empleados, v.gasto_terminacion);

  return { limpio: { valores: v, edad, revisor, reexpresados, distribuyo_utilidades: distribuyo }, ajustes };
}

// ---------------------------------------------------------------- 03: ratios

/** Indicadores continuos que 03_ratios_2024.py calcula y que usa el modelo. */
export function ratios03(l) {
  const v = l.valores;
  const { activos_totales: a, pasivos_totales: p, activos_corrientes: ac, pasivos_corrientes: pc, efectivo: ef, inventarios: inv } = v;
  const { ingresos: ing, ganancia_bruta: gb, costo_ventas: cv, ebit, ganancia_neta: un, costos_financieros: cf } = v;
  const { gastos_administracion: adm, gastos_ventas: gv, impuesto_renta: imp, otros_ingresos: otros } = v;
  const { flujo_operacion: fo, flujo_inversion: fi, flujo_financiacion: ff } = v;
  const signo = (x, neg, pos, cero) => (x < 0 ? neg : x > 0 ? pos : cero);

  const ori = v.resultado_integral - un;
  const ingresosTotales = ing + otros;

  return {
    // Archivo 2: balance
    Razon_Corriente: clip(pc > 0 ? ac / pc : ac > 0 ? 10 : 0, 0, 10),
    Prueba_Acida: clip(pc > 0 ? (ac - inv) / pc : ac - inv > 0 ? 10 : 0, 0, 10),
    Ratio_Caja_Inmediata: clip(pc > 0 ? ef / pc : ef > 0 ? 5 : 0, 0, 5),
    Capital_Trabajo_Sobre_Activos: clip(a > 0 ? (ac - pc) / a : -1, -1, 1),
    Nivel_Endeudamiento: clip(a > 0 ? p / a : 2, 0, 2),
    Ratio_Activos_Intangibles_Humo: clip(a > 0 ? v.intangibles / a : 0, 0, 1),
    Ratio_Financiacion_DIAN: clip(a > 0 ? v.impuestos_corrientes / a : 0, 0, 1),
    Ratio_Deuda_Rescate_Corto_Plazo: clip(a > 0 ? v.otros_pasivos_financieros_corrientes / a : 0, 0, 1),
    // Archivo 3: resultados
    Margen_Bruto: clip(ing > 0 ? gb / ing : gb < 0 ? -1 : 0, -1, 1),
    Margen_Operacional_EBIT: clip(ing > 0 ? ebit / ing : signo(ebit, -1, 1, 0), -1, 1),
    Margen_Neto: clip(ing > 0 ? un / ing : signo(un, -1, 1, 0), -1, 1),
    ROA_Operativo: clip(a > 0 ? ebit / a : -1, -1, 1),
    Cobertura_Intereses: clip(cf > 0 ? ebit / cf : signo(ebit, -5, 10, 0), -5, 10),
    Rotacion_Inventario: clip(inv > 0 ? cv / inv : 0, 0, 50),
    Peso_Burocracia_Admin: clip(gb > 0 ? adm / gb : adm > 0 ? 2 : 0, 0, 2),
    Peso_Gasto_Ventas: clip(gb > 0 ? gv / gb : gv > 0 ? 2 : 0, 0, 2),
    Carga_Impositiva_DIAN: clip(imp <= 0 ? 0 : ebit <= 0 ? 1 : imp / ebit, 0, 1),
    Ratio_Dependencia_Otros_Ingresos: clip(ingresosTotales > 0 ? otros / ingresosTotales : 0, 0, 1),
    // Archivo 4: ORI
    Proporcion_ORI_Sobre_Activos: clip(a > 0 ? ori / a : 0, -1, 1),
    // Archivo 5: flujos de efectivo
    Ratio_Calidad_Ganancias: clip(un > 0 ? fo / un : fo < 0 ? -1 : fo > 0 ? 0.5 : 0, -1, 2),
    Brecha_Caja_vs_Utilidad: clip(a > 0 ? (fo - un) / a : 0, -1, 1),
    Ratio_Cobertura_Efectivo_Inmediata: clip(pc > 0 ? fo / pc : signo(fo, -1, 1, 0), -1, 2),
    Ratio_Flujo_Inversion_Activos: clip(a > 0 ? fi / a : 0, -1, 1),
    Ratio_Flujo_Financiacion_Activos: clip(a > 0 ? ff / a : 0, -1, 1),
    // Archivo 8: cartera
    Ratio_Cartera_Toxica: clip(v.cxc_total > 0 ? v.cxc_vencidas / v.cxc_total : 0, 0, 1),
    Ratio_Cartera_Perdida_360d: clip(v.cxc_total > 0 ? v.cxc_vencidas_360 / v.cxc_total : 0, 0, 1),
    // Archivo 14: proveedores
    Ratio_Morosidad_Severa: clip(pc > 0 ? v.cxp_vencidas / pc : 0, 0, 1),
    Ratio_Deuda_Vencida_Mas_360d: clip(pc > 0 ? v.cxp_vencidas_360 / pc : 0, 0, 1),
    // Archivo 17: señales de ajuste y nómina
    Ratio_Despidos_Terminacion: clip(v.gasto_empleados > 0 ? v.gasto_terminacion / v.gasto_empleados : 0, 0, 1),
    Ratio_Liquidacion_Activos_Fijos: clip(a > 0 ? (v.ganancia_venta_activos + v.perdida_venta_activos) / a : 0, 0, 1),
    Ratio_Peso_Nomina_Ingresos: clip(ing > 0 ? v.gasto_empleados / ing : v.gasto_empleados > 0 ? 1 : 0, 0, 1),
  };
}

// ---------------------------------------------------------------- 04: ratios adicionales del modelo

/** division_segura() de 04_modelo.py: si el denominador no es positivo devuelve el valor por defecto. */
const divisionSegura = (num, den, defecto, lo, hi) => {
  if (!(den > 0)) return defecto;
  const r = num / den;
  return Number.isNaN(r) ? defecto : clip(r, lo, hi);
};

export function ratios04(l) {
  const v = l.valores;
  const { activos_totales: a, pasivos_totales: p, patrimonio: pat, ganancia_neta: un, pasivos_corrientes: pc, activos_corrientes: ac } = v;
  const patInercial = pat + un;
  return {
    ROE: divisionSegura(un, pat, -2, -2, 2),
    ROA_Neto: divisionSegura(un, a, -1, -1, 1),
    Colchon_Patrimonio_Sobre_Pasivos: divisionSegura(pat, p, 5, 0, 5),
    Ratio_Patrimonio_Inercial_Sobre_Activos: divisionSegura(patInercial, a, -1, -1, 1),
    Tasa_Consumo_Patrimonio: divisionSegura(Math.max(0, -un), pat, 5, 0, 5),
    Tasa_Agotamiento_Efectivo: divisionSegura(Math.max(0, -v.flujo_operacion), v.efectivo, 5, 0, 5),
    Concentracion_Deuda_Corto_Plazo: divisionSegura(pc, p, 0, 0, 1),
    Impacto_Intereses_Sobre_Patrimonio: divisionSegura(v.costos_financieros, pat, 2, 0, 2),
    Tasa_Costo_Implicito_Deuda: divisionSegura(v.costos_financieros, p, 0, 0, 1),
    Rotacion_Activos_Totales: divisionSegura(v.ingresos, a, 0, 0, 10),
    Peso_Mora_Proveedores_En_Patrimonio: divisionSegura(v.cxp_vencidas, pat, 5, 0, 5),
    Deficit_Corriente_Sobre_Patrimonio: divisionSegura(Math.max(0, pc - ac), pat, 5, 0, 5),
    Log_Activos: Math.log1p(Math.max(0, a)),
    Log_Patrimonio: Math.log1p(Math.max(0, pat)),
    Patrimonio_Tangible_Sobre_Activos: divisionSegura(pat - v.intangibles, a, -1, -1, 1),
    Patrimonio_Depurado_Sobre_Activos: divisionSegura(pat - v.intangibles - v.cxc_vencidas_360, a, -1, -1, 1),
  };
}

/** Crudo -> variables del modelo, en el orden `nombres` (modelo.features). */
export function variablesDelModelo(entrada, nombres) {
  const { limpio, ajustes } = limpiar(entrada);
  const ratios = { ...ratios03(limpio), Edad_Empresa_Anios: limpio.edad, ...ratios04(limpio) };
  const x = nombres.map((n) => ratios[n]);
  const falta = nombres.filter((n, i) => typeof x[i] !== 'number' || !Number.isFinite(x[i]));
  if (falta.length > 0) throw new Error(`El pipeline no produjo las variables: ${falta.join(', ')}`);
  return { x, ratios, limpio, ajustes };
}

// ---------------------------------------------------------------- entrada de la API

const FACTOR_A_MILES = { pesos: 1 / 1000, miles: 1, millones: 1000 };
const MAX_ABS = 1e15; // en la unidad ingresada; evita desbordes y entradas absurdas

/** Valida el cuerpo de la solicitud y lo convierte a la entrada de limpiar() (valores en miles de pesos). */
export function validarEntrada(cuerpo) {
  if (typeof cuerpo !== 'object' || cuerpo === null || Array.isArray(cuerpo)) throw error400('Solicitud inválida');
  const factor = FACTOR_A_MILES[cuerpo.unidad];
  if (factor === undefined) throw error400('Unidad inválida', { campo: 'unidad' });
  const ids = new Set(CAMPOS.map((c) => c.id));
  const bruto = cuerpo.valores ?? {};
  if (typeof bruto !== 'object' || Array.isArray(bruto)) throw error400('Valores inválidos');
  const valores = {};
  for (const [id, x] of Object.entries(bruto)) {
    if (!ids.has(id)) throw error400('Campo desconocido', { campo: id });
    if (x === null || x === '') continue;
    if (typeof x !== 'number' || !Number.isFinite(x) || Math.abs(x) > MAX_ABS) throw error400('Valor numérico inválido', { campo: id });
    valores[id] = x * factor;
  }

  const emp = cuerpo.empresa ?? {};
  const texto = (campo, max) => {
    const s = emp[campo];
    if (s === undefined || s === null || s === '') return null;
    if (typeof s !== 'string' || s.length > max) throw error400('Dato de empresa inválido', { campo });
    return s.trim();
  };
  const si_no = (campo) => {
    const s = texto(campo, 2);
    if (s !== null && s !== 'SI' && s !== 'NO') throw error400('Dato de empresa inválido', { campo });
    return s;
  };
  // Ambas fechas son opcionales: sin fecha de constitución el script 02 usa la edad mediana del panel;
  // sin fecha de corte se asume el cierre de 2024 con el que se entrenó el modelo.
  const constitucion = texto('fecha_constitucion', 10);
  const corte = texto('fecha_corte', 10) ?? '2024-12-31';
  if (constitucion !== null && parsearFecha(constitucion) === null) throw error400('Fecha de constitución inválida', { campo: 'fecha_constitucion' });
  if (parsearFecha(corte) === null) throw error400('Fecha de corte inválida', { campo: 'fecha_corte' });
  if (constitucion !== null && new Date(parsearFecha(constitucion)).getUTCFullYear() < 1900) throw error400('Fecha de constitución inválida', { campo: 'fecha_constitucion' });
  if (constitucion !== null && parsearFecha(constitucion) > parsearFecha(corte)) throw error400('La constitución es posterior al corte', { campo: 'fecha_constitucion' });
  const revisor = texto('revisor', 60);
  if (revisor !== null && !REVISORES.includes(revisor)) throw error400('Concepto del revisor inválido', { campo: 'revisor' });
  const nit = texto('nit', 12);
  if (nit !== null && !/^\d{5,12}$/.test(nit)) throw error400('NIT inválido', { campo: 'nit' });

  return {
    entrada: {
      valores,
      fecha_constitucion: constitucion,
      fecha_corte: corte,
      revisor,
      reexpresados: si_no('reexpresados'),
      distribuyo_utilidades: si_no('distribuyo_utilidades'),
    },
    identidad: {
      razon_social: texto('razon_social', 120) ?? 'Mi empresa',
      nit,
      ciiu: texto('ciiu', 200),
    },
    unidad: cuerpo.unidad,
  };
}

/** Revisiones de coherencia que no impiden calcular pero conviene mostrar. Trabaja con valores ya limpios (miles). */
export function advertencias(entrada, limpio, ajustes = []) {
  const v = limpio.valores;
  const avisos = [];
  const aviso = (codigo, params = {}, nivel = 'aviso') => avisos.push({ codigo, nivel, params });
  if (v.activos_totales <= 0) aviso('activos_no_positivos');
  if (v.patrimonio < 0) aviso('patrimonio_negativo');
  const cuadre = Math.abs(v.activos_totales - (v.pasivos_totales + v.patrimonio));
  if (v.activos_totales > 0 && cuadre > 0.01 * v.activos_totales) aviso('balance_descuadrado', { pct: (100 * cuadre) / v.activos_totales });
  if (v.pasivos_corrientes > v.pasivos_totales) aviso('pasivo_corriente_mayor');
  if (v.activos_corrientes > v.activos_totales) aviso('activo_corriente_mayor');
  const brutaEsperada = v.ingresos - v.costo_ventas;
  if (entrada.valores.costo_ventas != null && v.ingresos > 0 && Math.abs(v.ganancia_bruta - brutaEsperada) > 0.01 * v.ingresos) aviso('bruta_inconsistente');
  if (v.ingresos === 0) aviso('sin_ingresos');
  if (v.activos_totales > 0 && v.activos_totales < 100) aviso('montos_pequenos'); // < $100.000 en pesos: casi seguro una unidad equivocada
  if (!String(entrada.fecha_corte).startsWith('2024')) aviso('corte_distinto', { corte: entrada.fecha_corte }, 'info');
  if (entrada.valores.pasivos_corrientes == null) aviso('pasivos_corrientes_vacios');
  if (ajustes.some((a) => a.codigo === 'edad_imputada')) aviso('edad_asumida', { edad: limpio.edad });
  return avisos;
}

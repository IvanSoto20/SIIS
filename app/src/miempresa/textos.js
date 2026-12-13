// Mensajes que explican qué hizo el pipeline con los datos propios (códigos que devuelve el servidor).
import { CAMPOS } from './parser.js';

const etiquetaDe = Object.fromEntries(CAMPOS.map((c) => [c.id, c.etiqueta]));
export const nombreCampo = (id) => etiquetaDe[id] ?? id;

const miles = (n) => new Intl.NumberFormat('es-CO', { maximumFractionDigits: 1 }).format(n);

export const AVISOS = {
  activos_no_positivos: () => 'El total de activos es 0 o negativo: los ratios que dividen por activos toman su valor por defecto y el resultado no es confiable.',
  patrimonio_negativo: () => 'El patrimonio es negativo: la empresa ya está en quiebra técnica. El modelo se entrenó con empresas sanas (patrimonio no negativo), así que este resultado no es confiable.',
  balance_descuadrado: ({ pct }) => `El balance no cuadra: activos ≠ pasivos + patrimonio (diferencia de ${pct.toFixed(1).replace('.', ',')} % de los activos). Revisa las cifras o la unidad.`,
  pasivo_corriente_mayor: () => 'Los pasivos corrientes superan a los pasivos totales.',
  activo_corriente_mayor: () => 'Los activos corrientes superan a los activos totales.',
  bruta_inconsistente: () => 'La ganancia bruta no coincide con ingresos menos costo de ventas.',
  sin_ingresos: () => 'No hay ingresos ordinarios: los márgenes y rotaciones toman los valores por defecto del modelo.',
  montos_pequenos: () => 'Los montos son muy pequeños (activos menores a $100.000). ¿Elegiste la unidad correcta (pesos, miles o millones)?',
  corte_distinto: ({ corte }) => `La fecha de corte (${corte}) no es de 2024. El modelo se entrenó con cierres de 2024 para predecir 2025; se aplica igual, pero interpreta con cautela.`,
  edad_asumida: ({ edad }) => `No hay una fecha de constitución utilizable: se asumió la edad mediana del panel (${edad.toFixed(1).replace('.', ',')} años). Indícala para un resultado más fiel.`,
  pasivos_corrientes_vacios: () => 'No ingresaste los pasivos corrientes: se tomaron como 0, lo que afecta liquidez y varios ratios.',
};

export function textoAviso(a) {
  return (AVISOS[a.codigo] ?? (() => a.codigo))(a.params ?? {});
}

const lista = (ids) => ids.map(nombreCampo).join(', ');

export const AJUSTES = {
  edad_imputada: (a) => `La fecha de constitución no se pudo usar: se aplicó la edad mediana del panel (${a.despues.toFixed(1).replace('.', ',')} años).`,
  imputado_cero: (a) => {
    const sinORI = a.campos.filter((c) => c !== 'resultado_integral');
    const partes = [];
    if (a.campos.includes('resultado_integral')) partes.push('Sin resultado integral, se usó la ganancia neta.');
    if (sinORI.length) partes.push(`Se tomaron como 0 los campos vacíos: ${lista(sinORI)}.`);
    return partes.join(' ');
  },
  escala_cxp: (a) => `Obligaciones vencidas (${miles(a.antes)}) mayores a 50 veces el pasivo corriente: se asumió un error de escala (pesos en vez de miles) y se dividieron entre 1.000.`,
  tope_cxp: () => 'Las obligaciones vencidas se limitaron al pasivo corriente, y las de más de 360 días a las vencidas totales.',
  ganancia_negativa_reclasificada: () => 'Una ganancia negativa por venta de activos se reclasificó como pérdida.',
  escala_venta_activos: (a) => `La ganancia por venta de activos (${miles(a.antes)}) superaba 10 veces el activo total: se dividió entre 1.000.`,
  escala_nomina: (a) => `El gasto en empleados (${miles(a.antes)}) superaba 10 veces los costos y gastos: se asumió un error de escala y se dividió entre 1.000.`,
};

export const textoAjuste = (a) => (AJUSTES[a.codigo] ?? (() => a.codigo))(a);

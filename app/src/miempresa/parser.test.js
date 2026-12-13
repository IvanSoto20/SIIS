import test from 'node:test';
import assert from 'node:assert/strict';
import { CAMPOS, normalizar, normalizarRevisor, parsearFecha, parsearNumero, parsearTabla, plantillaCsv, reconocerCampo } from './parser.js';

test('números: formato colombiano, anglosajón, paréntesis y símbolos', () => {
  const casos = [
    ['1.234.567', 1234567], ['1,234,567', 1234567], ['1.234.567,89', 1234567.89], ['1,234,567.89', 1234567.89],
    ['1234567', 1234567], ['12,5', 12.5], ['12.5', 12.5], ['1.234', 1234], ['1,234', 1234], ['0,123', 0.123], ['0.5', 0.5],
    ['(1.234)', -1234], ['-1.234', -1234], ['−1.234', -1234], ['1.234-', -1234], ['$ 1.234.567', 1234567], ['($1.234)', -1234], ['COP 5.000', 5000],
    ['100.000', 100000], ['1 234 567', 1234567], [' 42 ', 42], ['0', 0],
  ];
  for (const [texto, esperado] of casos) assert.equal(parsearNumero(texto), esperado, texto);
  for (const vacio of ['', '  ', '-', '—', null, undefined]) assert.equal(parsearNumero(vacio), null, String(vacio));
  for (const malo of ['abc', '12%', '1.2.3', '1,23,4', '12a', '1.2345.6']) assert.ok(Number.isNaN(parsearNumero(malo)), malo);
});

test('fechas: aaaa-mm-dd y dd/mm/aaaa; rechaza las imposibles', () => {
  assert.equal(parsearFecha('2024-12-31'), '2024-12-31');
  assert.equal(parsearFecha('31/12/2024'), '2024-12-31');
  assert.equal(parsearFecha('5-3-2010'), '2010-03-05');
  assert.equal(parsearFecha('2023-02-30'), null);
  assert.equal(parsearFecha('hola'), null);
});

test('catálogo: cada nombre del SIIS, etiqueta y sinónimo apunta a su propio campo (sin choques)', () => {
  for (const c of CAMPOS) {
    assert.equal(reconocerCampo(c.columna)?.id, c.id, `columna de ${c.id}`);
    assert.equal(reconocerCampo(c.etiqueta)?.id, c.id, `etiqueta de ${c.id}`);
    for (const s of c.sinonimos) assert.equal(reconocerCampo(s)?.id, c.id, `sinónimo "${s}" de ${c.id}`);
  }
});

test('reconocimiento: variantes reales de un estado financiero', () => {
  const casos = {
    'TOTAL ACTIVOS': 'activos_totales', 'Total Activo Corriente': 'activos_corrientes', 'Total pasivo corriente': 'pasivos_corrientes',
    'Efectivo y equivalentes de efectivo': null, // no está en el catálogo: se deja sin asignar en vez de adivinar
    'Efectivo y equivalentes al efectivo': 'efectivo', '1.1.05 Efectivo y equivalentes al efectivo': 'efectivo',
    'Ventas netas': 'ingresos', 'Utilidad operacional': 'ebit', 'Utilidad neta': 'ganancia_neta', 'Gastos financieros': 'costos_financieros',
    'Total activos no corrientes': null, 'Total pasivos no corrientes': null, 'Total patrimonio': 'patrimonio',
    'Total de activos (Assets)': 'activos_totales', 'Total activos (nota 5)': 'activos_totales',
  };
  for (const [texto, id] of Object.entries(casos)) assert.equal(reconocerCampo(texto)?.id ?? null, id, texto);
});

const estadoExcel = [
  'Razón social\tMi Empresa SAS',
  'NIT\t900.123.456-7',
  'Fecha de constitución\t17/02/2012',
  'Fecha de corte\t31/12/2024',
  'Cifras en miles de pesos',
  '',
  'ACTIVOS\t2024\t2023',
  'Efectivo y equivalentes al efectivo\t1.200.000\t900.000',
  'Inventarios\t3.400.000\t3.100.000',
  'Total activos corrientes\t8.000.000\t7.000.000',
  'Total activos\t20.000.000\t18.000.000',
  'Total pasivos corrientes\t5.000.000\t4.500.000',
  'Total pasivos\t9.000.000\t8.500.000',
  'Patrimonio total\t11.000.000\t9.500.000',
  'Utilidad neta\t(250.000)\t300.000',
  'Concepto desconocido\t77',
].join('\n');

test('pegado vertical desde Excel: asigna campos, datos de la empresa y unidad', () => {
  const r = parsearTabla(estadoExcel);
  assert.equal(r.formato, 'vertical');
  assert.equal(r.unidad, 'miles');
  assert.deepEqual(r.identidad, { razon_social: 'Mi Empresa SAS', nit: '9001234567', fecha_constitucion: '2012-02-17', fecha_corte: '2024-12-31' });
  const v = Object.fromEntries(r.filas.filter((f) => f.estado === 'ok').map((f) => [f.id, f.valor]));
  assert.deepEqual(v, { efectivo: 1200000, inventarios: 3400000, activos_corrientes: 8000000, activos_totales: 20000000, pasivos_corrientes: 5000000, pasivos_totales: 9000000, patrimonio: 11000000, ganancia_neta: -250000 });
  assert.equal(r.filas.find((f) => f.etiqueta === 'Concepto desconocido').estado, 'sin_asignar');
  assert.ok(r.ignoradas.some((l) => l.startsWith('ACTIVOS')), 'la fila de años no se toma como dato');
});

test('pegado: se puede elegir la segunda columna numérica (año anterior)', () => {
  const r = parsearTabla(estadoExcel, { columna: 2 });
  assert.equal(r.filas.find((f) => f.id === 'activos_totales').valor, 18000000);
  assert.equal(r.filas.find((f) => f.id === 'ganancia_neta').valor, 300000);
});

test('pegado horizontal: encabezados en la primera fila y valores en la segunda', () => {
  const r = parsearTabla('Total activos\tTotal pasivos\tPatrimonio total\tIngresos\n1.000\t400\t600\t2.500');
  assert.equal(r.formato, 'horizontal');
  assert.deepEqual(Object.fromEntries(r.filas.map((f) => [f.id, f.valor])), { activos_totales: 1000, pasivos_totales: 400, patrimonio: 600, ingresos: 2500 });
});

test('pegado sin tabuladores (copiado de un PDF) y con punto y coma', () => {
  const pdf = parsearTabla('Total activos   1.234.567\nTotal pasivos 500.000\nPatrimonio total  734.567');
  assert.deepEqual(pdf.filas.map((f) => [f.id, f.valor]), [['activos_totales', 1234567], ['pasivos_totales', 500000], ['patrimonio', 734567]]);
  const pc = parsearTabla('Total activos;1.234.567,50\nTotal pasivos;500.000');
  assert.equal(pc.filas[0].valor, 1234567.5);
});

test('un número con coma decimal pegado sin tabuladores no se confunde con un CSV', () => {
  const r = parsearTabla('Total activos 1.234,56');
  assert.equal(r.filas[0].valor, 1234.56);
});

test('duplicados e inválidos se marcan sin perder la fila', () => {
  const r = parsearTabla('Total activos\t100\nActivos totales\t200\nPatrimonio\t12%\nPatrimonio total\t50');
  assert.deepEqual(r.filas.map((f) => f.estado), ['ok', 'duplicado', 'ok']);
  assert.equal(r.filas[0].valor, 100, 'si hay dos filas para el mismo campo manda la primera');
  assert.ok(r.ignoradas.includes('Patrimonio\t12%'), 'un valor que no es número se informa como línea ignorada');
});

test('archivos CSV con coma como delimitador y comillas', () => {
  const r = parsearTabla('"Total activos","1.234"\n"Total pasivos","(500)"', { delimitador: ',' });
  assert.deepEqual(r.filas.map((f) => [f.id, f.valor]), [['activos_totales', 1234], ['pasivos_totales', -500]]);
});

test('la plantilla se puede volver a leer: todos los campos y datos de la empresa quedan reconocidos', () => {
  const lineas = plantillaCsv().split('\n');
  const inicio = lineas.findIndex((l) => l.startsWith('Total de activos'));
  const rellena = lineas.map((l, i) => {
    if (i >= inicio) return `${l}${i * 10}`;
    if (l.startsWith('Razón social')) return `${l}Mi Empresa SAS`;
    if (l.startsWith('Fecha de constitución')) return `${l}2016-03-14`;
    if (l.startsWith('Concepto del revisor')) return `${l}Con salvedad`;
    if (l.startsWith('Distribuyó')) return l.replace(';No', ';Sí');
    return l;
  }).join('\n');
  const r = parsearTabla(rellena);
  assert.equal(r.unidad, 'pesos', 'la nota sobre las unidades no se confunde con la unidad elegida');
  assert.equal(r.filas.filter((f) => f.estado === 'ok').length, CAMPOS.length);
  assert.deepEqual(r.identidad, {
    razon_social: 'Mi Empresa SAS', fecha_constitucion: '2016-03-14', fecha_corte: '2024-12-31', revisor: '02. CON SALVEDAD', reexpresados: 'NO', distribuyo_utilidades: 'SI',
  });
  assert.equal(normalizar('Ñandú — Día'), 'nandu dia');
});

test('revisor fiscal: se entiende texto libre y los códigos del SIIS', () => {
  const casos = { 'Dictamen limpio': '03. LIMPIO', 'Sin salvedades': '03. LIMPIO', 'Opinión con salvedades': '02. CON SALVEDAD', 'Adverso': '04. NEGATIVO',
    'Abstención de opinión': '01. ABSTENCIÓN DE OPINIÓN', 'No tiene revisor fiscal': '00. NO APLICA / SIN OBLIGACIÓN', '02. CON SALVEDAD': '02. CON SALVEDAD', 'quién sabe': null };
  for (const [t, c] of Object.entries(casos)) assert.equal(normalizarRevisor(t) ?? null, c, t);
});

import test, { before, after } from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import zlib from 'node:zlib';
import app from '../app.js';
import { limpiar } from '../pipeline.js';

const golden = JSON.parse(zlib.gunzipSync(fs.readFileSync(new URL('./golden_pipeline.json.gz', import.meta.url))).toString('utf8'));
let servidor;
let base;
before(async () => {
  await new Promise((ok) => (servidor = app.listen(0, ok)));
  base = `http://127.0.0.1:${servidor.address().port}`;
});
after(() => servidor.close());

const post = (ruta, cuerpo) =>
  fetch(base + ruta, { method: 'POST', headers: { 'content-type': 'application/json' }, body: JSON.stringify(cuerpo) })
    .then(async (r) => ({ status: r.status, body: await r.json() }));

const solicitud = (caso, unidad = 'miles') => {
  const k = unidad === 'pesos' ? 1000 : unidad === 'millones' ? 1 / 1000 : 1;
  const e = caso.entrada;
  return {
    unidad,
    empresa: { razon_social: 'Mi empresa SAS', fecha_constitucion: e.fecha_constitucion, fecha_corte: e.fecha_corte, revisor: e.revisor, reexpresados: e.reexpresados, distribuyo_utilidades: e.distribuyo_utilidades },
    valores: Object.fromEntries(Object.entries(e.valores).map(([id, v]) => [id, v === null ? null : v * k])),
  };
};
// una empresa sana, con todos los campos informados y sin correcciones
const caso = golden.casos.find((c) => c.entrada.fecha_constitucion && c.entrada.valores.pasivos_corrientes != null && Object.values(c.entrada.valores).every((v) => v !== null));

test('datos crudos de una empresa del dataset -> misma probabilidad que el flujo del dataset', async () => {
  assert.ok(caso, 'hay un caso completo en la fixture');
  const propia = await post('/api/propia/predecir', solicitud(caso));
  assert.equal(propia.status, 200);
  assert.ok(Math.abs(propia.body.prediccion.probabilidad - caso.probabilidad) < 1e-9);
  const delDataset = await post('/api/predict', { nit: caso.nit });
  assert.ok(Math.abs(propia.body.prediccion.probabilidad - delDataset.body.prediccion.probabilidad) < 1e-9);
  assert.equal(propia.body.origen, 'propia');
  assert.equal(propia.body.verificacion, null, 'no hay resultado real que contrastar');
  assert.equal(propia.body.explicacion.variables.length, 48);
  const { explicacion: e } = propia.body;
  assert.ok(Math.abs(e.valor_base_logit + e.suma_contribuciones - e.logit) < 1e-9);
});

test('la unidad (pesos, miles, millones) no cambia el resultado de los ratios', async () => {
  const miles = (await post('/api/propia/predecir', solicitud(caso, 'miles'))).body;
  const pesos = (await post('/api/propia/predecir', solicitud(caso, 'pesos'))).body;
  const millones = (await post('/api/propia/predecir', solicitud(caso, 'millones'))).body;
  for (const r of [pesos, millones]) assert.ok(Math.abs(r.prediccion.probabilidad - miles.prediccion.probabilidad) < 1e-9);
});

test('la respuesta documenta el proceso: entradas, ajustes de limpieza y advertencias', async () => {
  const conAjuste = golden.casos.find((c) => limpiar(c.entrada).ajustes.some((a) => a.codigo === 'escala_nomina'));
  const r = (await post('/api/propia/predecir', solicitud(conAjuste))).body;
  assert.ok(r.pipeline.ajustes.some((a) => a.codigo === 'escala_nomina'));
  assert.equal(r.pipeline.unidad, 'miles');
  assert.ok(Math.abs(r.prediccion.probabilidad - conAjuste.probabilidad) < 1e-9, 'con el ajuste aplicado coincide con el flujo del dataset');
  assert.ok(Array.isArray(r.pipeline.advertencias));
});

test('advertencias: patrimonio negativo, balance descuadrado y unidad sospechosa', async () => {
  const s = solicitud(caso);
  s.valores.patrimonio = -5000;
  const r = (await post('/api/propia/predecir', s)).body;
  const codigos = r.pipeline.advertencias.map((a) => a.codigo);
  assert.ok(codigos.includes('patrimonio_negativo') && codigos.includes('balance_descuadrado'));
  const chico = solicitud(caso);
  for (const k of ['activos_totales', 'pasivos_totales', 'patrimonio', 'activos_corrientes', 'efectivo']) chico.valores[k] = 1;
  assert.ok((await post('/api/propia/predecir', chico)).body.pipeline.advertencias.some((a) => a.codigo === 'montos_pequenos'));
});

test('validación: obligatorios, campos desconocidos, tipos, fechas y unidad', async () => {
  const sin = solicitud(caso);
  delete sin.valores.efectivo;
  const falta = await post('/api/propia/predecir', sin);
  assert.equal(falta.status, 400);
  assert.deepEqual(falta.body.faltan, ['efectivo']);

  const mal = (cambio) => { const s = solicitud(caso); cambio(s); return post('/api/propia/predecir', s); };
  assert.equal((await mal((s) => { s.valores.inventada = 1; })).status, 400);
  assert.equal((await mal((s) => { s.valores.ebit = '123'; })).status, 400);
  assert.equal((await mal((s) => { s.valores.ebit = 1e30; })).status, 400);
  assert.equal((await mal((s) => { s.unidad = 'dolares'; })).status, 400);
  assert.equal((await mal((s) => { s.empresa.fecha_constitucion = '2024-02-30'; })).status, 400);
  assert.equal((await mal((s) => { s.empresa.fecha_constitucion = '2025-06-01'; s.empresa.fecha_corte = '2024-12-31'; })).status, 400);
  assert.equal((await mal((s) => { s.empresa.revisor = 'otro'; })).status, 400);
  assert.equal((await mal((s) => { s.empresa.nit = '12'; })).status, 400);
  assert.equal((await post('/api/propia/predecir', null)).status, 400);
  assert.equal((await post('/api/propia/predecir', [])).status, 400);
});

test('los errores no devuelven los datos enviados', async () => {
  const s = solicitud(caso);
  s.valores.activos_totales = 987654321.123;
  s.valores.inventada = 5;
  const r = await post('/api/propia/predecir', s);
  assert.equal(r.status, 400);
  assert.ok(!JSON.stringify(r.body).includes('987654321'));
});

test('catálogo de campos: 34 campos, 9 obligatorios', async () => {
  const r = await (await fetch(`${base}/api/propia/campos`)).json();
  assert.equal(r.campos.length, 34);
  assert.equal(r.campos.filter((c) => c.requerido).length, 9);
  assert.equal(r.secciones.length, 4);
  assert.ok(r.revisores.includes('03. LIMPIO'));
});

test('las fechas son opcionales: sin constitución se usa la edad mediana del panel y se avisa', async () => {
  const s = solicitud(caso);
  delete s.empresa.fecha_constitucion;
  delete s.empresa.fecha_corte;
  const r = await post('/api/propia/predecir', s);
  assert.equal(r.status, 200);
  assert.equal(r.body.pipeline.fecha_corte, '2024-12-31', 'sin corte se asume el cierre de 2024');
  assert.ok(Math.abs(r.body.pipeline.edad_anios - 18.335387) < 1e-5, 'edad mediana del script 02');
  assert.ok(r.body.pipeline.advertencias.some((a) => a.codigo === 'edad_asumida'));
  assert.ok(r.body.pipeline.ajustes.some((a) => a.codigo === 'edad_imputada'));
});

test('con constitución y sin corte se usa el cierre de 2024; con fecha presente pero inválida se rechaza', async () => {
  const s = solicitud(caso);
  delete s.empresa.fecha_corte;
  const ok = await post('/api/propia/predecir', s);
  assert.equal(ok.status, 200);
  assert.ok(Math.abs(ok.body.prediccion.probabilidad - caso.probabilidad) < 1e-9);
  assert.ok(!ok.body.pipeline.advertencias.some((a) => a.codigo === 'edad_asumida'));
  const mala = solicitud(caso);
  mala.empresa.fecha_constitucion = 'ayer';
  assert.equal((await post('/api/propia/predecir', mala)).status, 400);
});

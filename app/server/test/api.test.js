import test, { before, after } from 'node:test';
import assert from 'node:assert/strict';
import app from '../app.js';

let servidor;
let base;
before(async () => {
  await new Promise((ok) => (servidor = app.listen(0, ok)));
  base = `http://127.0.0.1:${servidor.address().port}`;
});
after(() => servidor.close());

const get = (ruta) => fetch(base + ruta).then(async (r) => ({ status: r.status, body: await r.json() }));
const post = (ruta, cuerpo) =>
  fetch(base + ruta, { method: 'POST', headers: { 'content-type': 'application/json' }, body: JSON.stringify(cuerpo) })
    .then(async (r) => ({ status: r.status, body: await r.json() }));

test('health y meta', async () => {
  const h = await get('/api/health');
  assert.equal(h.body.empresas, 19937);
  const m = await get('/api/meta');
  assert.equal(m.body.corte, 0.1);
  assert.equal(m.body.variables.length, 48);
});

test('busqueda por razon social (sin tildes) y por NIT', async () => {
  const porNombre = await get('/api/empresas?q=ingenieros servicios');
  assert.ok(porNombre.body.total >= 1);
  assert.ok(porNombre.body.resultados.some((e) => e.nit === '800000090'));
  const porNit = await get('/api/empresas?q=800000090');
  assert.equal(porNit.body.resultados[0].nit, '800000090');
  assert.deepEqual((await get('/api/empresas?q=a')).body.resultados, []);
});

test('predict devuelve semaforo, explicacion aditiva y verificacion', async () => {
  const r = await post('/api/predict', { nit: '800000090' });
  assert.equal(r.status, 200);
  const { prediccion, explicacion, verificacion } = r.body;
  assert.ok(prediccion.probabilidad > 0 && prediccion.probabilidad < 1);
  assert.equal(prediccion.semaforo, prediccion.probabilidad >= prediccion.corte ? 'rojo' : 'verde');
  assert.equal(explicacion.variables.length, 48);
  assert.ok(Math.abs(explicacion.valor_base_logit + explicacion.suma_contribuciones - explicacion.logit) < 1e-9);
  assert.equal(typeof verificacion.resultado_real_2025.quiebra, 'boolean');
});

test('antes de predecir no se expone ningun dato del resultado', async () => {
  const prohibidas = /prob|semaforo|quiebra|riesgo|oof|real/i;
  const perfil = await get('/api/empresas/800000090');
  const busqueda = await get('/api/empresas?q=800000090');
  const azar = await get('/api/ejemplo?tipo=rojo');
  for (const r of [perfil, busqueda, azar]) assert.doesNotMatch(JSON.stringify(r.body), prohibidas);
  assert.deepEqual(Object.keys(azar.body).sort(), ['ciiu', 'nit', 'razon_social']);
  const meta = await get('/api/meta');
  assert.ok(!JSON.stringify(meta.body).includes('"nit"'), 'meta no debe traer empresas');
});

test('entradas invalidas', async () => {
  assert.equal((await post('/api/predict', { nit: "1; DROP TABLE" })).status, 400);
  assert.equal((await post('/api/predict', {})).status, 400);
  assert.equal((await post('/api/predict', { nit: '999999999' })).status, 404);
  assert.equal((await get('/api/empresas/abc')).status, 404);
  assert.equal((await get('/api/noexiste')).status, 404);
  const malJson = await fetch(base + '/api/predict', { method: 'POST', headers: { 'content-type': 'application/json' }, body: '{' });
  assert.equal(malJson.status, 400);
});

import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import zlib from 'node:zlib';
import { datos } from '../data.js';
import { limpiar, ratios03, ratios04, variablesDelModelo } from '../pipeline.js';
import { probabilidad } from '../lightgbm.js';

const golden = JSON.parse(zlib.gunzipSync(fs.readFileSync(new URL('./golden_pipeline.json.gz', import.meta.url))).toString('utf8'));
const casi = (a, b, tol = 1e-9) => Math.abs(a - b) <= tol * Math.max(1, Math.abs(b));

test(`la fixture trae ${golden.casos.length} empresas reales con sus salidas de los scripts`, () => {
  assert.ok(golden.casos.length > 2000);
  assert.equal(golden.features.length, 48);
});

test('02_limpieza: el JS deja cada valor igual que el script (incluye correcciones de escala y topes)', () => {
  let conAjustes = 0;
  for (const c of golden.casos) {
    const { limpio, ajustes } = limpiar(c.entrada);
    if (ajustes.some((a) => a.codigo !== 'imputado_cero')) conAjustes += 1;
    for (const [id, esperado] of Object.entries(c.limpio.valores)) {
      assert.ok(casi(limpio.valores[id], esperado, 1e-12), `${c.nit} ${id}: ${limpio.valores[id]} vs ${esperado}`);
    }
    assert.ok(casi(limpio.edad, c.limpio.edad, 1e-12), `${c.nit} edad`);
    assert.equal(limpio.revisor, c.limpio.revisor, `${c.nit} revisor`);
    assert.equal(limpio.reexpresados, c.limpio.reexpresados);
    assert.equal(limpio.distribuyo_utilidades, c.limpio.distribuyo_utilidades);
  }
  assert.ok(conAjustes >= 100, `se esperaban casos con correcciones, hubo ${conAjustes}`);
});

test('03 + 04: las 48 variables del JS coinciden con las del dashboard de 04_modelo.py', () => {
  const { modelo } = datos();
  assert.deepEqual(modelo.features, golden.features);
  for (const c of golden.casos) {
    const { x } = variablesDelModelo(c.entrada, modelo.features);
    modelo.features.forEach((nombre, j) => assert.ok(casi(x[j], c.features[nombre]), `${c.nit} ${nombre}: ${x[j]} vs ${c.features[nombre]}`));
  }
});

test('crudo -> pipeline -> modelo da la misma probabilidad que el flujo del dataset', () => {
  const { modelo } = datos();
  let maxDif = 0;
  for (const c of golden.casos) {
    const { x } = variablesDelModelo(c.entrada, modelo.features);
    maxDif = Math.max(maxDif, Math.abs(probabilidad(modelo, x) - c.probabilidad));
  }
  assert.ok(maxDif < 1e-9, `diferencia maxima ${maxDif}`);
});

test('las etapas se pueden usar por separado', () => {
  const c = golden.casos[0];
  const { limpio } = limpiar(c.entrada);
  assert.equal(Object.keys(ratios03(limpio)).length, 31);
  assert.equal(Object.keys(ratios04(limpio)).length, 16);
});

// ---- Reglas de limpieza una por una, con casos construidos a mano (incluye los bordes de cada umbral)
const base = () => ({
  valores: {
    activos_totales: 1000, pasivos_totales: 400, patrimonio: 600, activos_corrientes: 500, efectivo: 100,
    ingresos: 2000, ganancia_bruta: 800, ebit: 200, ganancia_neta: 120,
    pasivos_corrientes: 100, costo_ventas: 1200, gastos_administracion: 300, gastos_ventas: 200,
  },
  fecha_constitucion: '2010-06-30',
  fecha_corte: '2024-12-31',
});
const conCambios = (c) => { const b = base(); Object.assign(b.valores, c); return b; };

test('limpieza: "tres ceros de más" en obligaciones vencidas solo si superan 50 veces el pasivo corriente', () => {
  const justo = limpiar(conCambios({ cxp_vencidas: 5000, cxp_vencidas_360: 10 })); // 50x exacto: no se corrige (se topa al pasivo corriente)
  assert.equal(justo.limpio.valores.cxp_vencidas, 100);
  assert.ok(!justo.ajustes.some((a) => a.codigo === 'escala_cxp'));
  const pasa = limpiar(conCambios({ cxp_vencidas: 5100, cxp_vencidas_360: 2000 })); // 51x: /1000
  assert.ok(pasa.ajustes.some((a) => a.codigo === 'escala_cxp'));
  assert.equal(pasa.limpio.valores.cxp_vencidas, 5.1);
  assert.equal(pasa.limpio.valores.cxp_vencidas_360, 2);
});

test('limpieza: la mora a más de 360 días nunca supera la mora total', () => {
  const r = limpiar(conCambios({ cxp_vencidas: 30, cxp_vencidas_360: 90 }));
  assert.equal(r.limpio.valores.cxp_vencidas_360, 30);
});

test('limpieza: ganancia por venta de activos negativa se reclasifica como pérdida', () => {
  const r = limpiar(conCambios({ ganancia_venta_activos: -50, perdida_venta_activos: 20 }));
  assert.equal(r.limpio.valores.ganancia_venta_activos, 0);
  assert.equal(r.limpio.valores.perdida_venta_activos, 70);
});

test('limpieza: venta de activos mayor a 10 veces el activo total se divide por 1000', () => {
  assert.equal(limpiar(conCambios({ ganancia_venta_activos: 10000 })).limpio.valores.ganancia_venta_activos, 1000); // 10x exacto: no se divide, se topa
  assert.equal(limpiar(conCambios({ ganancia_venta_activos: 20000 })).limpio.valores.ganancia_venta_activos, 20);
});

test('limpieza: nómina mayor a 10 veces los gastos se divide por 1000 y nunca queda por debajo de las indemnizaciones', () => {
  const r = limpiar(conCambios({ gasto_empleados: 50000, gasto_terminacion: 5000 })); // gastos = 1700, 17000 es el umbral
  assert.equal(r.limpio.valores.gasto_empleados, 50);
  assert.equal(r.limpio.valores.gasto_terminacion, 5);
  const r2 = limpiar(conCambios({ gasto_empleados: 10, gasto_terminacion: 30 }));
  assert.equal(r2.limpio.valores.gasto_empleados, 30);
});

test('limpieza: vacíos se imputan con 0 y el resultado integral vacío toma la ganancia neta', () => {
  const r = limpiar(base());
  assert.equal(r.limpio.valores.inventarios, 0);
  assert.equal(r.limpio.valores.resultado_integral, 120);
  assert.deepEqual(r.limpio.valores.flujo_operacion, 0);
  assert.equal(r.limpio.revisor, '00. NO APLICA / SIN OBLIGACIÓN');
  assert.equal(r.limpio.reexpresados, 'NO');
});

test('limpieza: edad = días entre constitución y corte / 365,25; fecha inválida usa la mediana del panel', () => {
  const r = limpiar(base());
  assert.ok(casi(r.limpio.edad, 5298 / 365.25, 1e-12));
  const mala = limpiar({ ...base(), fecha_constitucion: '2030-01-01' }); // año fuera de 1900-2025: el script la descarta
  assert.ok(mala.ajustes.some((a) => a.codigo === 'edad_imputada'));
  const corregida = limpiar({ ...base(), fecha_constitucion: '0199-03-01' }); // error de digitación conocido: 0199 -> 1999
  assert.ok(corregida.limpio.edad > 25 && corregida.limpio.edad < 26);
});

test('limpieza: sin las cuentas estructurales no se evalúa', () => {
  const b = base();
  delete b.valores.efectivo;
  assert.throws(() => limpiar(b), (e) => e.status === 400 && e.faltan.includes('efectivo'));
});

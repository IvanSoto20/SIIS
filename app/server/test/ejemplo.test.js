import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import { predecirPropia, datos } from '../data.js';
import { parsearTabla } from '../../src/miempresa/parser.js';

// El mismo recorrido que hace el usuario: abrir el CSV de ejemplo, interpretarlo como si lo pegara y calcular.
const csv = fs.readFileSync(new URL('../../public/ejemplos/ejemplo-empresa-riesgo-alto.csv', import.meta.url), 'utf8').replace(/^\ufeff/, '');

function solicitudDesdeCsv() {
  const r = parsearTabla(csv);
  assert.equal(r.filas.filter((f) => f.estado !== 'ok').length, 0, 'todas las filas del ejemplo se reconocen');
  return {
    unidad: r.unidad,
    empresa: r.identidad,
    valores: Object.fromEntries(r.filas.map((f) => [f.id, f.valor])),
    interpretado: r,
  };
}

test('el ejemplo se interpreta completo: 34 campos, unidad y datos de la empresa', () => {
  const s = solicitudDesdeCsv();
  assert.equal(Object.keys(s.valores).length, 34);
  assert.equal(s.unidad, 'pesos');
  assert.equal(s.empresa.razon_social, 'Distribuciones Alimentarias del Valle S.A.S.');
  assert.equal(s.empresa.revisor, '02. CON SALVEDAD');
  assert.equal(s.empresa.fecha_constitucion, '2016-03-14');
});

test('la empresa ficticia no existe en el dataset', () => {
  const { emp } = datos();
  const s = solicitudDesdeCsv();
  assert.ok(!emp.nit.includes(s.empresa.nit));
  assert.ok(!emp.razon_social.some((n) => n.toUpperCase() === s.empresa.razon_social.toUpperCase()));
});

test('el ejemplo da semáforo ROJO, sin advertencias ni correcciones de datos', () => {
  const { interpretado, ...cuerpo } = solicitudDesdeCsv();
  const r = predecirPropia(cuerpo);
  assert.equal(r.prediccion.semaforo, 'rojo');
  assert.ok(r.prediccion.probabilidad > 0.25, `probabilidad ${r.prediccion.probabilidad}`);
  assert.ok(r.prediccion.percentil_riesgo > 99);
  assert.deepEqual(r.pipeline.advertencias, [], 'las cifras cuadran: ninguna advertencia');
  assert.deepEqual(r.pipeline.ajustes, [], 'no hubo que corregir ni imputar nada');
  assert.equal(r.empresa.concepto_revisor_fiscal, '02. CON SALVEDAD');
});

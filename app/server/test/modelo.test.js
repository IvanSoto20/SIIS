import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import { datos } from '../data.js';
import { contribuciones, logit, probabilidad, valorBase } from '../lightgbm.js';

const leer = (n) => JSON.parse(fs.readFileSync(new URL(`./${n}`, import.meta.url), 'utf8'));
const ref = leer('referencia_shap.json');
const probsPython = leer('referencia_probs.json');

test('la probabilidad en Node coincide con LightGBM (Python) en las 19.937 empresas', () => {
  const { modelo, emp } = datos();
  let maxDif = 0;
  for (let i = 0; i < emp.n; i++) {
    maxDif = Math.max(maxDif, Math.abs(probabilidad(modelo, emp.x[i]) - probsPython[i]));
  }
  assert.ok(maxDif < 1e-9, `diferencia maxima ${maxDif}`);
});

test('el valor base coincide con el de LightGBM', () => {
  const { modelo, meta } = datos();
  assert.ok(Math.abs(valorBase(modelo) - meta.valor_base_logit) < 1e-9);
});

test('TreeSHAP en Node coincide con pred_contrib de LightGBM', () => {
  const { modelo, emp, meta } = datos();
  ref.indices.forEach((i, k) => {
    const phi = contribuciones(modelo, emp.x[i]);
    phi.forEach((v, j) => assert.ok(Math.abs(v - ref.contribuciones[k][j]) < 1e-9, `empresa ${i}, variable ${j}: ${v} vs ${ref.contribuciones[k][j]}`));
    const suma = phi.reduce((s, v) => s + v, 0);
    assert.ok(Math.abs(meta.valor_base_logit + suma - logit(modelo, emp.x[i])) < 1e-9, 'aditividad');
  });
});

// Inferencia de un modelo LightGBM binario (arboles exportados por src/05_exportar_app.py)
// y valores SHAP exactos por arbol (TreeSHAP, algoritmo de Lundberg et al. 2018).
// Sin dependencias: asi la funcion serverless de Vercel no necesita Python ni binarios nativos.

const MISSING_ZERO = 1;
const MISSING_NAN = 2;
const ZERO_THRESHOLD = 1e-35;

const sigmoide = (z) => 1 / (1 + Math.exp(-z));

/** Devuelve true si la muestra baja por la rama izquierda del nodo interno `i`. */
function vaIzquierda(arbol, i, x) {
  let v = x[arbol.f[i]];
  const mt = arbol.mt[i];
  if (Number.isNaN(v) && mt !== MISSING_NAN) v = 0;
  if ((mt === MISSING_ZERO && Math.abs(v) <= ZERO_THRESHOLD) || (mt === MISSING_NAN && Number.isNaN(v))) {
    return arbol.dl[i] === 1;
  }
  return v <= arbol.t[i];
}

function valorArbol(arbol, x) {
  if (arbol.t.length === 0) return arbol.v[0];
  let nodo = 0;
  while (nodo >= 0) nodo = vaIzquierda(arbol, nodo, x) ? arbol.l[nodo] : arbol.r[nodo];
  return arbol.v[~nodo];
}

/** Suma de hojas (log-odds) para un vector de variables ordenado como `modelo.features`. */
export function logit(modelo, x) {
  let s = 0;
  for (const arbol of modelo.arboles) s += valorArbol(arbol, x);
  return s;
}

export function probabilidad(modelo, x) {
  return sigmoide(logit(modelo, x));
}

// ---------------------------------------------------------------- TreeSHAP

const cobertura = (arbol, ref) => (ref >= 0 ? arbol.c[ref] : arbol.vc[~ref]);

function extender(camino, pz, po, pi) {
  const n = camino.map((e) => ({ ...e }));
  const l = n.length;
  n.push({ d: pi, z: pz, o: po, w: l === 0 ? 1 : 0 });
  for (let i = l - 1; i >= 0; i--) {
    n[i + 1].w += (po * n[i].w * (i + 1)) / (l + 1);
    n[i].w = (pz * n[i].w * (l - i)) / (l + 1);
  }
  return n;
}

function desextender(camino, idx) {
  const n = camino.map((e) => ({ ...e }));
  const l = n.length - 1;
  const { o, z } = n[idx];
  let siguiente = n[l].w;
  for (let j = l - 1; j >= 0; j--) {
    if (o !== 0) {
      const tmp = n[j].w;
      n[j].w = (siguiente * (l + 1)) / ((j + 1) * o);
      siguiente = tmp - (n[j].w * z * (l - j)) / (l + 1);
    } else {
      n[j].w = (n[j].w * (l + 1)) / (z * (l - j));
    }
  }
  for (let j = idx; j < l; j++) {
    n[j].d = n[j + 1].d;
    n[j].z = n[j + 1].z;
    n[j].o = n[j + 1].o;
  }
  n.pop();
  return n;
}

function sumaDesextendida(camino, idx) {
  const l = camino.length - 1;
  const { o, z } = camino[idx];
  let siguiente = camino[l].w;
  let total = 0;
  for (let j = l - 1; j >= 0; j--) {
    if (o !== 0) {
      const tmp = (siguiente * (l + 1)) / ((j + 1) * o);
      total += tmp;
      siguiente = camino[j].w - (tmp * z * (l - j)) / (l + 1);
    } else {
      total += camino[j].w / ((z * (l - j)) / (l + 1));
    }
  }
  return total;
}

function recorrer(arbol, x, phi, ref, camino, pz, po, pi) {
  camino = extender(camino, pz, po, pi);
  if (ref < 0) {
    const hoja = arbol.v[~ref];
    for (let i = 1; i < camino.length; i++) {
      phi[camino[i].d] += sumaDesextendida(camino, i) * (camino[i].o - camino[i].z) * hoja;
    }
    return;
  }
  const izq = arbol.l[ref];
  const der = arbol.r[ref];
  const caliente = vaIzquierda(arbol, ref, x) ? izq : der;
  const frio = caliente === izq ? der : izq;
  const feat = arbol.f[ref];
  let iz = 1;
  let io = 1;
  const previo = camino.findIndex((e, k) => k > 0 && e.d === feat);
  if (previo !== -1) {
    iz = camino[previo].z;
    io = camino[previo].o;
    camino = desextender(camino, previo);
  }
  const rj = arbol.c[ref];
  recorrer(arbol, x, phi, caliente, camino, (iz * cobertura(arbol, caliente)) / rj, io, feat);
  recorrer(arbol, x, phi, frio, camino, (iz * cobertura(arbol, frio)) / rj, 0, feat);
}

/**
 * Contribucion de cada variable al log-odds de la prediccion (valores SHAP).
 * Cumple: valor_base + sum(contribuciones) = logit(x).
 */
export function contribuciones(modelo, x) {
  const phi = new Float64Array(modelo.features.length);
  for (const arbol of modelo.arboles) {
    if (arbol.t.length === 0) continue; // arbol de una hoja: solo aporta al valor base
    recorrer(arbol, x, phi, 0, [], 1, 1, -1);
  }
  return phi;
}

/** Valor esperado de un arbol (media de hojas ponderada por cobertura). */
function valorEsperadoArbol(arbol) {
  if (arbol.t.length === 0) return arbol.v[0];
  const rec = (ref) => {
    if (ref < 0) return arbol.v[~ref];
    const izq = arbol.l[ref];
    const der = arbol.r[ref];
    return (rec(izq) * cobertura(arbol, izq) + rec(der) * cobertura(arbol, der)) / arbol.c[ref];
  };
  return rec(0);
}

export function valorBase(modelo) {
  return modelo.arboles.reduce((s, a) => s + valorEsperadoArbol(a), 0);
}

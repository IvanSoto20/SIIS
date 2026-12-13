// Interpreta datos financieros pegados desde Excel (o leídos de un CSV) y los asigna a los campos del formulario.
// Es una función pura: no toca el DOM ni la red. Las pruebas están en parser.test.js.
import catalogo from '../../shared/campos.json' with { type: 'json' };

export const CAMPOS = catalogo.campos;

/** minúsculas, sin tildes ni signos, espacios simples */
export function normalizar(texto) {
  return String(texto ?? '')
    .normalize('NFD')
    .replace(/[\u0300-\u036f]/g, '')
    .toLowerCase()
    .replace(/[^a-z0-9]+/g, ' ')
    .trim();
}

// ---------------------------------------------------------------- números

/**
 * Convierte un texto a número aceptando formato colombiano (1.234.567,89) y anglosajón (1,234,567.89),
 * paréntesis o signo menos como negativos y símbolos de moneda.
 * Devuelve null si está vacío (o es un guion) y NaN si no es un número.
 */
export function parsearNumero(entrada) {
  if (typeof entrada === 'number') return Number.isFinite(entrada) ? entrada : NaN;
  let s = String(entrada ?? '').replace(/[\s\u00a0]/g, '');
  if (s === '' || /^[-–—]+$/.test(s)) return null;
  let negativo = false;
  if (/^\(.*\)$/.test(s)) { negativo = true; s = s.slice(1, -1); }
  s = s.replace(/^\$|^COP|^cop/, '').replace(/\$/g, '');
  if (/^[-−–]/.test(s)) { negativo = !negativo; s = s.slice(1); }
  if (/-$/.test(s)) { negativo = !negativo; s = s.slice(0, -1); }
  if (!/^\d[\d.,]*$/.test(s)) return NaN;

  const puntos = (s.match(/\./g) ?? []).length;
  const comas = (s.match(/,/g) ?? []).length;
  let limpio;
  if (puntos > 0 && comas > 0) {
    // el último separador es el decimal
    const decimal = s.lastIndexOf('.') > s.lastIndexOf(',') ? '.' : ',';
    const miles = decimal === '.' ? ',' : '.';
    if (s.split(miles).slice(1).some((g, i, arr) => i < arr.length - 1 && g.length !== 3)) return NaN;
    limpio = s.split(miles).join('').replace(decimal, '.');
  } else if (puntos > 1 || comas > 1) {
    const sep = puntos > 1 ? '.' : ',';
    if (s.split(sep).slice(1).some((g) => g.length !== 3)) return NaN;
    limpio = s.split(sep).join('');
  } else if (puntos === 1 || comas === 1) {
    const sep = puntos === 1 ? '.' : ',';
    const [entero, fraccion] = s.split(sep);
    // "1.234" o "1,234": tres dígitos después del único separador se leen como miles (lo habitual en cifras en pesos)
    limpio = fraccion.length === 3 && entero.length <= 3 && entero !== '0' ? entero + fraccion : `${entero}.${fraccion}`;
  } else {
    limpio = s;
  }
  const n = Number(limpio);
  return Number.isFinite(n) ? (negativo ? -n : n) : NaN;
}

const pareceNumero = (celda) => {
  const t = String(celda ?? '').trim();
  return t !== '' && !/^[-–—]+$/.test(t) && !Number.isNaN(parsearNumero(t)) && /\d/.test(t);
};

// ---------------------------------------------------------------- fechas

/** dd/mm/aaaa, dd-mm-aaaa o aaaa-mm-dd -> 'aaaa-mm-dd' (o null) */
export function parsearFecha(texto) {
  const t = String(texto ?? '').trim();
  let a;
  let m;
  let d;
  let r = /^(\d{4})[-/.](\d{1,2})[-/.](\d{1,2})/.exec(t);
  if (r) [, a, m, d] = r;
  else if ((r = /^(\d{1,2})[-/.](\d{1,2})[-/.](\d{4})/.exec(t))) [, d, m, a] = r;
  else return null;
  const [A, M, D] = [Number(a), Number(m), Number(d)];
  const f = new Date(Date.UTC(A, M - 1, D));
  if (f.getUTCFullYear() !== A || f.getUTCMonth() !== M - 1 || f.getUTCDate() !== D) return null;
  return `${String(A).padStart(4, '0')}-${String(M).padStart(2, '0')}-${String(D).padStart(2, '0')}`;
}

// ---------------------------------------------------------------- reconocimiento de conceptos

const IDENTIDAD = {
  razon_social: ['razon social', 'razon social de la sociedad', 'nombre de la empresa', 'empresa', 'nombre'],
  nit: ['nit', 'numero de identificacion tributaria'],
  fecha_constitucion: ['fecha de constitucion', 'fecha constitucion', 'constitucion', 'fecha de creacion'],
  fecha_corte: ['fecha de corte', 'corte', 'fecha de cierre', 'cierre', 'fecha de los estados financieros'],
  ciiu: ['actividad economica', 'actividad', 'ciiu', 'sector', 'actividad principal'],
  revisor: ['concepto del revisor fiscal', 'revisor fiscal', 'dictamen del revisor fiscal', 'opinion del revisor fiscal', 'dictamen'],
  reexpresados: ['estados financieros reexpresados', 'reexpresados', 'estados reexpresados', 'informacion reexpresada'],
  distribuyo_utilidades: ['distribuyo utilidades', 'distribucion de utilidades', 'se aprobo distribuir utilidades', 'aprobo distribuir utilidades'],
};

/** Texto libre del concepto del revisor -> código que usa el modelo (o null si no se entiende). */
export function normalizarRevisor(texto) {
  const t = normalizar(texto);
  if (/^0[0-4]\b/.test(t)) return { '00': '00. NO APLICA / SIN OBLIGACIÓN', '01': '01. ABSTENCIÓN DE OPINIÓN', '02': '02. CON SALVEDAD', '03': '03. LIMPIO', '04': '04. NEGATIVO' }[t.slice(0, 2)];
  if (/abstenc|deneg/.test(t)) return '01. ABSTENCIÓN DE OPINIÓN';
  if (/limpio|sin salvedad|^favorable|razonable/.test(t)) return '03. LIMPIO'; // antes que "salvedad": "sin salvedades" no es "con salvedad"
  if (/salvedad|calificad/.test(t)) return '02. CON SALVEDAD';
  if (/negativ|adverso|desfavorable/.test(t)) return '04. NEGATIVO';
  if (/no aplica|no tiene|sin obligacion|no obligad|ninguno/.test(t)) return '00. NO APLICA / SIN OBLIGACIÓN';
  return null;
}

const aSiNo = (texto) => (/^(si|s|yes|true|1)$/.test(normalizar(texto)) ? 'SI' : /^(no|n|false|0)$/.test(normalizar(texto)) ? 'NO' : null);

function construirIndice() {
  const exacto = new Map(); // texto normalizado -> id
  const frases = []; // para el reconocimiento aproximado
  const agregar = (texto, id) => {
    const n = normalizar(texto);
    if (!n) return;
    if (!exacto.has(n)) exacto.set(n, id);
    frases.push({ frase: n, id, tokens: n.split(' ').length });
  };
  for (const c of CAMPOS) {
    c.sinonimos.forEach((s) => agregar(s, c.id));
    agregar(c.etiqueta, c.id);
    agregar(c.columna, c.id); // "Total de activos (Assets)"
    agregar(c.columna.replace(/\s*\([^)]*\)\s*$/, ''), c.id); // sin la etiqueta en inglés
    const ingles = /\(([^)]*)\)\s*$/.exec(c.columna);
    if (ingles) agregar(ingles[1].replace(/([a-z])([A-Z])/g, '$1 $2'), c.id); // "CurrentAssets" -> "Current Assets"
  }
  return { exacto, frases };
}
const INDICE = construirIndice();

/** Quita numeración de cuentas ("1.1.05 Efectivo", "A) Activos") y notas ("Nota 5") del comienzo/final de una etiqueta */
function limpiarEtiqueta(etiqueta) {
  return String(etiqueta ?? '')
    .replace(/^\s*(\d+(\.\d+)*\.?|[a-z]\))\s+/i, '')
    .replace(/\s*\(?nota\s*\d+\)?\s*$/i, '')
    .trim();
}

/** Devuelve { id, confianza: 'exacta' | 'aproximada' } o null */
export function reconocerCampo(etiqueta) {
  const base = limpiarEtiqueta(etiqueta);
  const variantes = [base, base.replace(/\s*\([^)]*\)\s*/g, ' ')];
  for (const v of variantes) {
    const id = INDICE.exacto.get(normalizar(v));
    if (id) return { id, confianza: 'exacta' };
  }
  // Aproximado: la etiqueta contiene un sinónimo completo y casi no sobra nada. Si hay empate entre campos, no se asigna.
  const n = normalizar(base);
  if (!n) return null;
  const tokens = n.split(' ').length;
  let mejor = null;
  let empate = false;
  for (const { frase, id, tokens: t } of INDICE.frases) {
    if (t < 2 || t / tokens < 0.75 || !` ${n} `.includes(` ${frase} `)) continue;
    if (!mejor || t > mejor.t) { mejor = { id, t }; empate = false; }
    else if (t === mejor.t && id !== mejor.id) empate = true;
  }
  return mejor && !empate ? { id: mejor.id, confianza: 'aproximada' } : null;
}

function reconocerIdentidad(etiqueta) {
  const base = limpiarEtiqueta(etiqueta);
  for (const variante of [base, base.replace(/\s*\([^)]*\)\s*/g, ' ')]) {
    const n = normalizar(variante);
    const clave = Object.entries(IDENTIDAD).find(([, lista]) => lista.includes(n))?.[0];
    if (clave) return clave;
  }
  return null;
}

// ---------------------------------------------------------------- división en celdas

/** Busca una línea que declare la unidad: "Cifras en miles de pesos", "Expresado en millones", "Unidad: pesos". */
function detectarUnidad(lineas) {
  for (const l of lineas) {
    if (!/^\s*"?(cifras|valores|montos|expresad[oa]s?|unidad|\(?en\s+(miles|millones|pesos))/i.test(l)) continue;
    const t = normalizar(l);
    if (/millon/.test(t)) return 'millones';
    if (/miles/.test(t)) return 'miles';
    if (/peso/.test(t)) return 'pesos';
  }
  return null;
}

/** Divide una línea en celdas respetando comillas (para CSV). */
function dividirCsv(linea, delimitador) {
  const celdas = [];
  let actual = '';
  let comillas = false;
  for (let i = 0; i < linea.length; i++) {
    const ch = linea[i];
    if (ch === '"') {
      if (comillas && linea[i + 1] === '"') { actual += '"'; i += 1; } else comillas = !comillas;
    } else if (ch === delimitador && !comillas) {
      celdas.push(actual);
      actual = '';
    } else actual += ch;
  }
  celdas.push(actual);
  return celdas.map((c) => c.trim());
}

/** Tabulador (Excel) o punto y coma. La coma solo se usa si quien llama lo pide (archivos .csv): en un texto pegado es decimal. */
function detectarDelimitador(lineas) {
  return ['\t', ';'].find((d) => lineas.some((l) => l.includes(d))) ?? null;
}

/** Línea sin delimitador (pegada desde un PDF): "Total activos   1.234.567" -> [etiqueta, número] */
function dividirPorEspacios(linea) {
  const m = /^(.*?\S)\s{2,}(\S.*)$/.exec(linea) ?? /^(.*?[^\d\s.,$()-])\s+([-(]?\$?\s*\d[\d.,]*\)?-?)\s*$/.exec(linea);
  return m ? [m[1], ...m[2].split(/\s{2,}/)] : [linea];
}

// ---------------------------------------------------------------- tabla completa

/**
 * Interpreta el texto pegado.
 * @param {string} texto
 * @param {{columna?: number}} opciones  columna: cuál de las columnas numéricas usar (1 = la primera)
 * @returns {{ formato, filas, identidad, unidad, ignoradas }}
 *   filas: [{ linea, etiqueta, crudo, valor, id, confianza, estado }], estado: 'ok' | 'duplicado' | 'invalido' | 'sin_asignar'
 */
export function parsearTabla(texto, { columna = 1, delimitador: forzado = null } = {}) {
  const lineas = String(texto ?? '').replace(/\r/g, '').split('\n').map((l) => l.replace(/\u00a0/g, ' ')).filter((l) => l.trim() !== '');
  const delimitador = forzado ?? detectarDelimitador(lineas);
  const matriz = lineas.map((l) => (delimitador ? dividirCsv(l, delimitador) : dividirPorEspacios(l.trim())));

  const identidad = {};
  const unidad = detectarUnidad(lineas);

  // ¿Formato horizontal? La primera fila trae al menos 3 nombres de campo y la siguiente números.
  if (matriz.length >= 2) {
    const encabezados = matriz[0].map((c) => reconocerCampo(c));
    const reconocidos = encabezados.filter(Boolean).length;
    const numericas = matriz[1].filter(pareceNumero).length;
    if (reconocidos >= 3 && numericas >= 3) {
      const filas = matriz[0].map((c, k) => {
        const rec = encabezados[k];
        const crudo = matriz[1][k] ?? '';
        const valor = parsearNumero(crudo);
        return { linea: 1, etiqueta: c, crudo, valor: Number.isNaN(valor) ? null : valor, id: rec?.id ?? null, confianza: rec?.confianza ?? null, estado: Number.isNaN(valor) ? 'invalido' : rec ? 'ok' : 'sin_asignar' };
      }).filter((f) => f.etiqueta !== '');
      marcarDuplicados(filas);
      return { formato: 'horizontal', filas, identidad, unidad, ignoradas: [] };
    }
  }

  const filas = [];
  const ignoradas = [];
  matriz.forEach((celdas, idx) => {
    const etiquetaIdx = celdas.findIndex((c) => c !== '' && !pareceNumero(c) && !/^[\d.\s-]+$/.test(c)); // salta códigos de cuenta (1.1.05)
    if (etiquetaIdx === -1) return ignoradas.push(lineas[idx]);
    const etiqueta = celdas[etiquetaIdx];
    const resto = celdas.slice(etiquetaIdx + 1);

    // Datos de la empresa (fechas, NIT, razón social): el valor es la siguiente celda no vacía
    const clave = reconocerIdentidad(etiqueta);
    if (clave) {
      const v = resto.find((c) => c !== '');
      if (v !== undefined) {
        if (clave.startsWith('fecha')) { const f = parsearFecha(v); if (f) identidad[clave] = f; }
        else if (clave === 'nit') { const nit = v.replace(/\D/g, ''); if (/^\d{5,12}$/.test(nit)) identidad.nit = nit; }
        else if (clave === 'revisor') { const r = normalizarRevisor(v); if (r) identidad.revisor = r; }
        else if (clave === 'reexpresados' || clave === 'distribuyo_utilidades') { const sn = aSiNo(v); if (sn) identidad[clave] = sn; }
        else identidad[clave] = v;
        return undefined;
      }
    }

    const numericas = resto.filter(pareceNumero);
    const rec0 = reconocerCampo(etiqueta);
    const soloAnios = numericas.length > 0 && numericas.every((c) => /^(19|20|21)\d{2}$/.test(c.trim()));
    if (numericas.length === 0 || (soloAnios && !rec0)) {
      // encabezados de sección ("ACTIVOS", "Nota", años...) o texto suelto
      return ignoradas.push(lineas[idx]);
    }
    const crudo = numericas[Math.min(columna, numericas.length) - 1];
    const valor = parsearNumero(crudo);
    const rec = reconocerCampo(etiqueta);
    return filas.push({ linea: idx + 1, etiqueta, crudo, valor: Number.isNaN(valor) ? null : valor, id: rec?.id ?? null, confianza: rec?.confianza ?? null, estado: Number.isNaN(valor) ? 'invalido' : rec ? 'ok' : 'sin_asignar' });
  });
  marcarDuplicados(filas);
  return { formato: 'vertical', filas, identidad, unidad, ignoradas };
}

/** Si dos filas apuntan al mismo campo, la primera manda y las demás quedan como duplicadas. */
export function marcarDuplicados(filas) {
  const vistos = new Set();
  for (const f of filas) {
    if (f.estado === 'invalido') continue;
    if (f.id && vistos.has(f.id)) f.estado = 'duplicado';
    else if (f.id) { vistos.add(f.id); f.estado = 'ok'; } else f.estado = 'sin_asignar';
  }
  return filas;
}

/** Plantilla de dos columnas (concepto; valor) lista para llenar en Excel. */
export function plantillaCsv() {
  const lineas = [
    'Concepto;Valor',
    'Razón social (opcional);',
    'NIT (opcional);',
    'Actividad económica (opcional);',
    'Fecha de constitución (opcional);',
    'Fecha de corte (opcional);2024-12-31',
    'Concepto del revisor fiscal (sin revisor / limpio / con salvedad / negativo / abstención);',
    'Estados financieros reexpresados (Sí/No);No',
    'Distribuyó utilidades (Sí/No);No',
    'Nota: en «Cifras en» escribe pesos, miles de pesos o millones de pesos;',
    'Cifras en;pesos',
  ];
  for (const c of CAMPOS) lineas.push(`${c.etiqueta}${c.requerido ? ' (obligatorio)' : ''};`);
  return lineas.join('\n');
}

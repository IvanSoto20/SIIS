const nf = (min, max) => new Intl.NumberFormat('es-CO', { minimumFractionDigits: min, maximumFractionDigits: max });
const f0 = nf(0, 0);
const f1 = nf(1, 1);
const f2 = nf(2, 2);
const f3 = nf(3, 3);

export const entero = (v) => f0.format(v);

/** Probabilidad (0-1) como porcentaje legible, con mas decimales cuando es muy pequena. */
export function porcentaje(p, decimales) {
  const v = p * 100;
  if (decimales !== undefined) return `${nf(decimales, decimales).format(v)} %`;
  if (Math.abs(v) >= 10) return `${f1.format(v)} %`;
  if (Math.abs(v) >= 1) return `${f2.format(v)} %`;
  return `${f3.format(v)} %`;
}

/** Valor de una variable segun su formato. */
export function valorVariable(v, formato) {
  switch (formato) {
    case 'pct':
      return `${f1.format(v * 100)} %`;
    case 'x':
      return f2.format(v);
    case 'anios':
      return `${f1.format(v)} años`;
    case 'log':
      return f2.format(v);
    default:
      return f2.format(v);
  }
}

/** Para variables de tamaño (log): monto aproximado en pesos. La fuente reporta en miles de pesos. */
export function montoDesdeLog(logValor) {
  const pesos = Math.expm1(logValor) * 1000;
  if (pesos >= 1e12) return `≈ $${f1.format(pesos / 1e12)} billones`;
  if (pesos >= 1e9) return `≈ $${f1.format(pesos / 1e9)} mil millones`;
  if (pesos >= 1e6) return `≈ $${f1.format(pesos / 1e6)} millones`;
  return `≈ $${entero(pesos)}`;
}

export const signado = (v, d = 2) => `${v > 0 ? '+' : v < 0 ? '−' : ''}${nf(d, d).format(Math.abs(v))}`;
export const percentil = (p) => `P${f0.format(Math.min(Math.max(p, 0), 100))}`;

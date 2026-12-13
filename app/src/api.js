async function pedir(ruta, opciones, signal) {
  const r = await fetch(ruta, { ...opciones, signal });
  let cuerpo = null;
  try {
    cuerpo = await r.json();
  } catch {
    /* respuesta sin JSON */
  }
  if (!r.ok) throw new Error(cuerpo?.error || `Error ${r.status}`);
  return cuerpo;
}

export const obtenerMeta = () => pedir('/api/meta');
export const buscarEmpresas = (q, signal) => pedir(`/api/empresas?q=${encodeURIComponent(q)}&limite=15`, undefined, signal);
export const obtenerPerfil = (nit) => pedir(`/api/empresas/${nit}`);
export const obtenerEjemplo = () => pedir('/api/ejemplo');
export const predecir = (nit) =>
  pedir('/api/predict', { method: 'POST', headers: { 'content-type': 'application/json' }, body: JSON.stringify({ nit }) });

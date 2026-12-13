import { useEffect, useRef, useState } from 'react';
import { buscarEmpresas } from '../api.js';
import { entero } from '../format.js';

export default function Buscador({ onSeleccionar, onAlAzar, seleccionado, inputRef }) {
  const [q, setQ] = useState('');
  const [res, setRes] = useState({ total: 0, resultados: [] });
  const [abierto, setAbierto] = useState(false);
  const [activo, setActivo] = useState(-1);
  const [buscando, setBuscando] = useState(false);
  const [error, setError] = useState(null);
  const caja = useRef(null);

  useEffect(() => {
    const texto = q.trim();
    if (texto.length < 2) {
      setRes({ total: 0, resultados: [] });
      setError(null);
      return undefined;
    }
    const ctrl = new AbortController();
    const t = setTimeout(async () => {
      setBuscando(true);
      try {
        setRes(await buscarEmpresas(texto, ctrl.signal));
        setActivo(-1);
        setError(null);
      } catch (e) {
        if (e.name !== 'AbortError') setError(e.message);
      } finally {
        if (!ctrl.signal.aborted) setBuscando(false);
      }
    }, 220);
    return () => {
      clearTimeout(t);
      ctrl.abort();
    };
  }, [q]);

  // Cierra la lista al hacer clic fuera
  useEffect(() => {
    const fuera = (e) => caja.current && !caja.current.contains(e.target) && setAbierto(false);
    document.addEventListener('mousedown', fuera);
    return () => document.removeEventListener('mousedown', fuera);
  }, []);

  const elegir = (e) => {
    setAbierto(false);
    setQ('');
    onSeleccionar(e.nit);
  };

  const teclas = (e) => {
    const n = res.resultados.length;
    if (e.key === 'ArrowDown' && n) { e.preventDefault(); setAbierto(true); setActivo((a) => (a + 1) % n); }
    else if (e.key === 'ArrowUp' && n) { e.preventDefault(); setActivo((a) => (a <= 0 ? n - 1 : a - 1)); }
    else if (e.key === 'Enter' && abierto && n) { e.preventDefault(); elegir(res.resultados[activo >= 0 ? activo : 0]); }
    else if (e.key === 'Escape') setAbierto(false);
  };

  const hayBusqueda = q.trim().length >= 2;
  const mostrar = abierto && hayBusqueda;

  return (
    <div className="buscador" ref={caja}>
      <div className="buscador__fila">
        <div className="buscador__campo">
          <svg viewBox="0 0 24 24" width="18" height="18" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" aria-hidden="true">
            <path d="M11 4a7 7 0 1 0 0 14 7 7 0 0 0 0-14z" /><path d="M21 21l-4.3-4.3" />
          </svg>
          <input
            ref={inputRef}
            type="text"
            role="combobox"
            aria-expanded={mostrar}
            aria-controls="lista-empresas"
            aria-label="Buscar empresa por razón social o NIT"
            value={q}
            onChange={(e) => { setQ(e.target.value); setAbierto(true); }}
            onFocus={() => setAbierto(true)}
            onKeyDown={teclas}
            placeholder="Razón social o NIT…"
            autoComplete="off"
            maxLength={80}
          />
          {buscando ? <span className="giro" aria-label="Buscando" /> : !q && <kbd className="atajo">/</kbd>}
        </div>
        <button type="button" className="boton boton--sec" onClick={onAlAzar}>Empresa al azar</button>
      </div>

      {mostrar && (
        <div className="buscador__lista" id="lista-empresas" role="listbox" aria-live="polite">
          {error && <p className="vacio-lista sube">{error}</p>}
          {!error && !buscando && res.resultados.length === 0 && <p className="vacio-lista">Sin resultados</p>}
          {res.resultados.map((e, i) => (
            <button
              type="button"
              role="option"
              aria-selected={i === activo}
              key={e.nit}
              className={`opcion ${i === activo ? 'opcion--activa' : ''} ${e.nit === seleccionado ? 'opcion--actual' : ''}`}
              onMouseEnter={() => setActivo(i)}
              onClick={() => elegir(e)}
            >
              <strong>{e.razon_social}</strong>
              <span className="mono">{e.nit}</span>
              <span className="mono">{e.ciiu.split(' - ')[0]}</span>
            </button>
          ))}
          {res.total > res.resultados.length && (
            <p className="vacio-lista">Mostrando {res.resultados.length} de {entero(res.total)}. Afina la búsqueda.</p>
          )}
        </div>
      )}
    </div>
  );
}

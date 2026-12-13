import { porcentaje } from '../format.js';
import Pasos from './Pasos.jsx';

const Icono = ({ d }) => (
  <svg viewBox="0 0 24 24" width="19" height="19" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
    {d.map((p) => <path key={p} d={p} />)}
  </svg>
);

const ITEMS = [
  { id: 'prediccion', texto: 'Predicción', icono: ['M11 4a7 7 0 1 0 0 14 7 7 0 0 0 0-14z', 'M21 21l-4.3-4.3'] },
  { id: 'miempresa', texto: 'Mi empresa', icono: ['M4 21V5l8-3 8 3v16', 'M9 21v-5h6v5', 'M9 9h.01', 'M12 9h.01', 'M15 9h.01', 'M9 12.5h.01', 'M12 12.5h.01', 'M15 12.5h.01'] },
  { id: 'historial', texto: 'Historial', icono: ['M12 7v5l3 2', 'M3 12a9 9 0 1 0 3-6.7', 'M3 4v4h4'] },
  { id: 'modelo', texto: 'Modelo', icono: ['M4 20V10', 'M10 20V4', 'M16 20v-7', 'M22 20H2'] },
];

export default function Navegacion({ vista, onCambiar, items, colapsado, onColapsar, flujo, onAbrirReciente }) {
  const recientes = items.slice(0, 5);
  return (
    <aside className="nav" aria-label="Navegación">
      <div className="nav__marca">
        <span className="nav__logo" aria-hidden="true"><i /><i /></span>
        <div className="nav__txt">
          <strong>Semáforo de insolvencia</strong>
          <span>SIIS · Supersociedades</span>
        </div>
        <button type="button" className="nav__colapsar" onClick={onColapsar} aria-label={colapsado ? 'Expandir menú' : 'Contraer menú'} aria-pressed={colapsado}>
          <svg viewBox="0 0 24 24" width="16" height="16" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
            <path d={colapsado ? 'M9 6l6 6-6 6' : 'M15 6l-6 6 6 6'} />
          </svg>
        </button>
      </div>

      <nav>
        <p className="nav__grupo nav__txt">Menú</p>
        <ul className="nav__lista">
          {ITEMS.map((it) => (
            <li key={it.id}>
              <button
                type="button"
                aria-label={it.texto}
                data-tip={it.texto}
                className={vista === it.id ? 'activa' : ''}
                aria-current={vista === it.id ? 'page' : undefined}
                onClick={() => onCambiar(it.id)}
              >
                <span className="nav__icono"><Icono d={it.icono} /></span>
                <span className="nav__txt">{it.texto}</span>
                {it.id === 'historial' && items.length > 0 && <b className="nav__contador">{items.length}</b>}
              </button>
              {it.id === 'prediccion' && (
                <div className={`nav__flujo ${vista === 'prediccion' ? 'nav__flujo--abierto' : ''}`}>
                  <div>
                    <Pasos {...flujo} />
                  </div>
                </div>
              )}
            </li>
          ))}
        </ul>
      </nav>

      {recientes.length > 0 && (
        <section className="nav__recientes nav__txt-bloque" aria-label="Consultas recientes">
          <p className="nav__grupo nav__txt">Recientes</p>
          <ul>
            {recientes.map((i) => {
              const { empresa, prediccion } = i.resultado;
              return (
                <li key={i.id}>
                  <button type="button" onClick={() => onAbrirReciente(i)} data-tip={empresa.razon_social} title={empresa.razon_social}>
                    <i className={`punto punto--${prediccion.semaforo}`} />
                    <span className="nav__txt reciente__nombre">{empresa.razon_social}</span>
                    <span className="nav__txt mono reciente__prob">{porcentaje(prediccion.probabilidad, 1)}</span>
                  </button>
                </li>
              );
            })}
          </ul>
        </section>
      )}

      <div className="nav__atajos nav__txt-bloque">
        <p className="nav__txt"><kbd>/</kbd> buscar empresa</p>
      </div>
    </aside>
  );
}

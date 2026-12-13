const PASOS = [
  { id: 1, texto: 'Empresa', sub: 'Buscar y elegir' },
  { id: 2, texto: 'Verificar', sub: 'Revisar la ficha' },
  { id: 3, texto: 'Modelo', sub: 'Ejecutar' },
  { id: 4, texto: 'Resultado', sub: 'Semáforo y factores' },
];

/** Indicador del flujo de predicción. Se usa en el menú lateral y, en móvil, sobre el contenido. */
export default function Pasos({ paso, hayPerfil, hayResultado, semaforo, onIr, clase = '' }) {
  const habilitado = (id) => id === 1 || (id === 2 && hayPerfil) || (id === 4 && hayResultado);
  const hecho = (id) => (id === 1 ? hayPerfil : id === 2 ? paso > 2 || hayResultado : id === 3 ? paso > 3 || hayResultado : false);

  return (
    <ol className={`pasos ${clase}`} aria-label="Pasos de la predicción">
      {PASOS.map((p) => {
        const actual = p.id === paso;
        const listo = hecho(p.id) && !actual;
        const estado = actual ? 'actual' : listo ? 'hecho' : p.id === 4 && hayResultado ? 'hecho' : 'pendiente';
        return (
          <li key={p.id} className={`paso-item paso-item--${estado}`}>
            <button
              type="button"
              disabled={!habilitado(p.id) || p.id === 3}
              onClick={() => onIr(p.id)}
              aria-current={actual ? 'step' : undefined}
              data-tip={`${p.id}. ${p.texto}`}
            >
              <span className={`paso-item__marca ${p.id === 4 && hayResultado ? `paso-item__marca--${semaforo}` : ''}`}>
                {listo || (p.id === 4 && hayResultado && !actual) ? (
                  <svg viewBox="0 0 16 16" width="12" height="12" aria-hidden="true"><path d="M3 8.5l3.2 3L13 4.8" fill="none" stroke="currentColor" strokeWidth="2.2" strokeLinecap="round" strokeLinejoin="round" /></svg>
                ) : (
                  p.id
                )}
              </span>
              <span className="paso-item__txt nav__txt">
                <strong>{p.texto}</strong>
                <small>{p.sub}</small>
              </span>
            </button>
          </li>
        );
      })}
    </ol>
  );
}

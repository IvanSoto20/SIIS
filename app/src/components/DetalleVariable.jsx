import { useEffect } from 'react';
import { createPortal } from 'react-dom';
import { montoDesdeLog, percentil, signado, valorVariable } from '../format.js';

const limitar = (x) => Math.min(Math.max(x, 0), 1);

/** Panel lateral con el detalle de una variable para la empresa consultada. */
export default function DetalleVariable({ v, info, onCerrar }) {
  useEffect(() => {
    const tecla = (e) => e.key === 'Escape' && onCerrar();
    document.addEventListener('keydown', tecla);
    return () => document.removeEventListener('keydown', tecla);
  }, [onCerrar]);

  const est = info?.estadisticas;
  const pos = (x) => (est && est.p95 > est.p05 ? limitar((x - est.p05) / (est.p95 - est.p05)) * 100 : 50);
  const fuera = est && (v.valor < est.p05 ? 'por debajo del P5' : v.valor > est.p95 ? 'por encima del P95' : null);
  const efecto = v.efecto === 'sube' ? 'Sube el riesgo' : v.efecto === 'baja' ? 'Baja el riesgo' : 'Efecto casi nulo';

  return createPortal(
    <div className="cajon-fondo" onMouseDown={(e) => e.target === e.currentTarget && onCerrar()}>
      <aside className="cajon" role="dialog" aria-modal="true" aria-label={`Detalle de ${v.etiqueta}`}>
        <header className="cajon__cab">
          <div>
            <span className="etiqueta">{v.grupo}</span>
            <h3>{v.etiqueta}</h3>
          </div>
          <button type="button" className="cajon__cerrar" onClick={onCerrar} aria-label="Cerrar detalle" autoFocus>✕</button>
        </header>

        <div className="cajon__valor">
          <span className="mono">{valorVariable(v.valor, v.formato)}</span>
          {v.formato === 'log' && <small>{montoDesdeLog(v.valor)}</small>}
        </div>

        <div className={`cajon__efecto cajon__efecto--${v.efecto}`}>
          <strong>{efecto}</strong>
          <span className="mono">{signado(v.contribucion, 3)} log-odds</span>
        </div>

        {est && (
          <section className="distribucion" aria-label="Posición frente al panel">
            <div className="distribucion__barra">
              <i className="distribucion__iqr" style={{ left: `${pos(est.p25)}%`, width: `${pos(est.p75) - pos(est.p25)}%` }} />
              <i className="distribucion__mediana" style={{ left: `${pos(est.mediana)}%` }} />
              <i className="distribucion__marca" style={{ left: `${pos(v.valor)}%` }} />
            </div>
            <div className="distribucion__ejes mono">
              <span>P5 {valorVariable(est.p05, v.formato)}</span>
              <span>P95 {valorVariable(est.p95, v.formato)}</span>
            </div>
            <p className="distribucion__nota">
              <span className="dist-leyenda dist-leyenda--iqr" />Rango P25–P75
              <span className="dist-leyenda dist-leyenda--med" />Mediana {valorVariable(est.mediana, v.formato)}
              <span className="dist-leyenda dist-leyenda--emp" />Empresa
            </p>
          </section>
        )}

        <dl className="lista-datos">
          <div><dt>Percentil en el panel</dt><dd className="mono">{percentil(v.percentil)}{fuera && <small> · {fuera}</small>}</dd></div>
          <div><dt>Mediana del panel</dt><dd className="mono">{valorVariable(v.mediana_panel, v.formato)}</dd></div>
          {est && <div><dt>Rango observado</dt><dd className="mono">{valorVariable(est.min, v.formato)} a {valorVariable(est.max, v.formato)}</dd></div>}
        </dl>

        {info?.descripcion && <p className="cajon__desc">{info.descripcion}</p>}
      </aside>
    </div>,
    document.body,
  );
}

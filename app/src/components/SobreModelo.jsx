import { entero, porcentaje } from '../format.js';

const dec = (v, d = 3) => v.toFixed(d).replace('.', ',');

function Calibracion({ filas }) {
  const lado = 280;
  const m = 36;
  const max = Math.max(...filas.flatMap((f) => [f.prob_media, f.tasa_real])) * 1.15;
  const x = (v) => m + (v / max) * (lado - m - 12);
  const y = (v) => lado - m - (v / max) * (lado - m - 12);
  const ticks = [0, 0.1, 0.2, 0.3, 0.4].filter((t) => t <= max);
  return (
    <svg viewBox={`0 0 ${lado} ${lado}`} className="grafico" role="img" aria-label="Calibración: probabilidad predicha frente a tasa real">
      {ticks.map((t) => (
        <g key={t}>
          <line x1={m} x2={lado - 8} y1={y(t)} y2={y(t)} stroke="#e3e5df" />
          <text x={x(t)} y={lado - m + 14} fontSize="9" textAnchor="middle" fill="#5d6866" className="mono">{Math.round(t * 100)}%</text>
          <text x={m - 6} y={y(t) + 3} fontSize="9" textAnchor="end" fill="#5d6866" className="mono">{Math.round(t * 100)}%</text>
        </g>
      ))}
      <line x1={x(0)} y1={y(0)} x2={x(max)} y2={y(max)} stroke="#8a9490" strokeDasharray="4 4" />
      {filas.map((f, i) => (
        <circle key={f.desde} cx={x(f.prob_media)} cy={y(f.tasa_real)} r="5" fill="#0e4a50" className="punto-cal" style={{ '--i': i }}>
          <title>{`Riesgo ${porcentaje(f.desde, 0)}–${porcentaje(f.hasta, 0)}: predicho ${porcentaje(f.prob_media, 1)}, real ${porcentaje(f.tasa_real, 1)} (n=${entero(f.empresas)})`}</title>
        </circle>
      ))}
      <text x={lado / 2 + 10} y={lado - 6} fontSize="10" textAnchor="middle" fill="#2c3836">Predicha</text>
      <text x="10" y={lado / 2 - 10} fontSize="10" textAnchor="middle" fill="#2c3836" transform={`rotate(-90 10 ${lado / 2 - 10})`}>Real</text>
    </svg>
  );
}

export default function SobreModelo({ meta }) {
  const mt = meta.metricas_validacion_cruzada;
  const mc = mt.matriz_confusion;
  const top = [...meta.variables].sort((a, b) => b.shap_medio - a.shap_medio).slice(0, 15);
  const maxShap = top[0].shap_medio;

  return (
    <div className="resultado">
      <section className="kpis aparece">
        <div className="kpi"><span>Empresas</span><strong className="mono">{entero(meta.n_empresas)}</strong></div>
        <div className="kpi"><span>Quiebras 2025</span><strong className="mono">{entero(meta.n_quiebras)} <small>{porcentaje(meta.tasa_base, 2)}</small></strong></div>
        <div className="kpi"><span>ROC-AUC</span><strong className="mono">{dec(mt.roc_auc)}</strong></div>
        <div className="kpi"><span>PR-AUC (azar {dec(meta.tasa_base)})</span><strong className="mono">{dec(mt.pr_auc)}</strong></div>
        <div className="kpi"><span>Corte del semáforo</span><strong className="mono">{porcentaje(meta.corte, 0)}</strong></div>
      </section>

      <div className="res-fila">
        <section className="panel aparece" style={{ '--d': '60ms' }}>
          <header className="panel__cab"><span>Matriz de confusión · corte {porcentaje(meta.corte, 0)}</span><span className="mono">Validación cruzada</span></header>
          <table className="confusion">
            <thead><tr><th /><th>Verde</th><th>Rojo</th></tr></thead>
            <tbody>
              <tr><th>Sanas</th><td className="ok mono">{entero(mc.verdaderos_negativos)}</td><td className="mal mono">{entero(mc.falsos_positivos)}</td></tr>
              <tr><th>Quiebras</th><td className="mal mono">{entero(mc.falsos_negativos)}</td><td className="ok mono">{entero(mc.verdaderos_positivos)}</td></tr>
            </tbody>
          </table>
          <dl className="lista-datos lista-datos--cols">
            <div><dt>Recall</dt><dd className="mono">{porcentaje(mt.recall, 1)}</dd></div>
            <div><dt>Precisión</dt><dd className="mono">{porcentaje(mt.precision, 1)}</dd></div>
          </dl>
        </section>
        <section className="panel aparece" style={{ '--d': '120ms' }}>
          <header className="panel__cab"><span>Calibración</span></header>
          <Calibracion filas={meta.calibracion} />
        </section>
      </div>

      <section className="panel aparece" style={{ '--d': '180ms' }}>
        <header className="panel__cab"><span>Sensibilidad al corte</span></header>
        <div className="tabla-scroll tabla-scroll--libre">
          <table>
            <thead>
              <tr><th className="num">Corte</th><th className="num">Marcadas</th><th className="num">Detectadas</th><th className="num">Falsas alarmas</th><th className="num">Recall</th><th className="num">Precisión</th></tr>
            </thead>
            <tbody>
              {meta.umbrales.map((u) => (
                <tr key={u.corte} className={u.corte === meta.corte ? 'fila-activa' : ''}>
                  <td className="num mono">{porcentaje(u.corte, 0)}</td>
                  <td className="num mono">{entero(u.marcadas)}</td>
                  <td className="num mono">{entero(u.detectadas)}</td>
                  <td className="num mono">{entero(u.falsas_alarmas)}</td>
                  <td className="num mono">{porcentaje(u.recall, 1)}</td>
                  <td className="num mono">{porcentaje(u.precision, 1)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>

      <section className="panel aparece" style={{ '--d': '240ms' }}>
        <header className="panel__cab"><span>Variables de mayor impacto (|SHAP| medio)</span></header>
        <ul className="barras">
          {top.map((v, i) => (
            <li key={v.nombre}>
              <span title={v.descripcion}>{v.etiqueta}</span>
              <div><i style={{ width: `${(v.shap_medio / maxShap) * 100}%`, '--i': i }} /></div>
              <b className="mono">{dec(v.shap_medio)}</b>
            </li>
          ))}
        </ul>
      </section>

      <details className="panel ficha aparece" style={{ '--d': '300ms' }}>
        <summary>Hiperparámetros</summary>
        <dl className="lista-datos lista-datos--cols">
          {Object.entries(meta.hiperparametros).map(([k, v]) => (
            <div key={k}><dt>{k}</dt><dd className="mono">{String(v)}</dd></div>
          ))}
        </dl>
      </details>
    </div>
  );
}

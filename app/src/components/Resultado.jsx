import { useMemo, useState } from 'react';
import { useContador, useMontado } from '../animaciones.js';
import Advertencias from './Advertencias.jsx';
import DetalleVariable from './DetalleVariable.jsx';
import ProcesoDatos from './ProcesoDatos.jsx';
import { entero, montoDesdeLog, percentil, porcentaje, signado, valorVariable } from '../format.js';

// Escala raíz cuadrada: separa las probabilidades bajas, que son las que importan.
const escala = (p) => Math.sqrt(Math.min(Math.max(p, 0), 1));
const MARCAS = [0.01, 0.05, 0.1, 0.25, 0.5, 1];

function Semaforo({ semaforo }) {
  return (
    <div className="luces" role="img" aria-label={`Semáforo en ${semaforo}`}>
      <i className={semaforo === 'rojo' ? 'luz luz--roja luz--on' : 'luz luz--roja'} />
      <i className={semaforo === 'verde' ? 'luz luz--verde luz--on' : 'luz luz--verde'} />
    </div>
  );
}

function Medidor({ probabilidad, corte, base }) {
  const listo = useMontado();
  return (
    <div className="medidor" role="img" aria-label={`Probabilidad ${porcentaje(probabilidad)}, corte ${porcentaje(corte, 0)}`}>
      <div className="medidor__barra">
        <div className="medidor__verde" style={{ width: `${escala(corte) * 100}%` }} />
        <div className="medidor__rojo" style={{ left: `${escala(corte) * 100}%` }} />
        <div className="medidor__base" style={{ left: `${escala(base) * 100}%` }} title={`Tasa base ${porcentaje(base)}`} />
        <div className="medidor__puntero" style={{ left: `${listo ? escala(probabilidad) * 100 : 0}%` }} />
      </div>
      <div className="medidor__marcas">
        {MARCAS.map((m) => <span key={m} style={{ left: `${escala(m) * 100}%` }}>{Math.round(m * 100)}%</span>)}
      </div>
    </div>
  );
}

function PanelSemaforo({ p }) {
  const rojo = p.semaforo === 'rojo';
  const animada = useContador(p.probabilidad);
  const t = p.tramo_historico;
  return (
    <section className={`panel panel--${p.semaforo} aparece`} style={{ '--d': '0ms' }} aria-label="Resultado del modelo">
      <header className="panel__cab"><span>Resultado del modelo</span><span className="mono">Corte {porcentaje(p.corte, 0)}</span></header>
      <div className="semaforo-fila">
        <Semaforo semaforo={p.semaforo} />
        <div>
          <p className={`estado estado--${p.semaforo}`}>{rojo ? 'Riesgo alto' : 'Riesgo bajo'}</p>
          <p className="probabilidad mono">{porcentaje(animada)}</p>
          <p className="etiqueta">Probabilidad de quiebra en 2025</p>
        </div>
      </div>
      <Medidor probabilidad={p.probabilidad} corte={p.corte} base={p.tasa_base} />
      <dl className="metricas">
        <div>
          <dt>Vs. tasa base ({porcentaje(p.tasa_base)})</dt>
          <dd className="mono">{p.veces_tasa_base >= 10 ? entero(p.veces_tasa_base) : p.veces_tasa_base.toFixed(1).replace('.', ',')}×</dd>
        </div>
        <div>
          <dt>Percentil de riesgo</dt>
          <dd className="mono">P{Math.round(p.percentil_riesgo)}</dd>
        </div>
        {t && (
          <div>
            <dt>Quiebra real, riesgo {Math.round(t.desde * 100)}–{Math.round(t.hasta * 100)} %</dt>
            <dd className="mono">{porcentaje(t.tasa_real, 1)} <small>{entero(t.quiebras)}/{entero(t.empresas)}</small></dd>
          </div>
        )}
      </dl>
    </section>
  );
}

function PanelContraste({ v, corte }) {
  const real = v.resultado_real_2025;
  const causas = [real.patrimonio_negativo && 'Patrimonio negativo', real.proceso_legal && 'Proceso legal'].filter(Boolean);
  return (
    <section className="panel aparece" style={{ '--d': '80ms' }} aria-label="Contraste con 2025">
      <header className="panel__cab"><span>Contraste con 2025</span></header>
      <div className={`resultado-real ${real.quiebra ? 'resultado-real--mala' : 'resultado-real--buena'}`}>
        <span className="etiqueta">Resultado real</span>
        <strong>{real.quiebra ? 'Entró en quiebra' : 'Siguió sana'}</strong>
        <span>{real.estado_2025}{causas.length > 0 && ` · ${causas.join(' + ')}`}</span>
      </div>
      <dl className="lista-datos">
        <div>
          <dt>Prob. validación cruzada</dt>
          <dd className="mono">
            <i className={`punto punto--${v.semaforo_validacion_cruzada}`} />
            {porcentaje(v.probabilidad_validacion_cruzada)}
          </dd>
        </div>
        <div>
          <dt>Semáforo validación cruzada</dt>
          <dd>{v.semaforo_validacion_cruzada === 'rojo' ? 'Rojo' : 'Verde'} (corte {porcentaje(corte, 0)})</dd>
        </div>
      </dl>
      <p className="pie-panel">La validación cruzada usa un modelo que no vio a esta empresa al entrenar.</p>
    </section>
  );
}

const FILTROS = [['todas', 'Todas'], ['sube', 'Suben'], ['baja', 'Bajan']];

function Contribuciones({ e, onDetalle }) {
  const [todas, setTodas] = useState(false);
  const [filtro, setFiltro] = useState('todas');
  const orden = e.variables;
  const candidatas = filtro === 'todas' ? orden : orden.filter((v) => v.efecto === filtro);
  const mostradas = todas ? candidatas : candidatas.slice(0, 10);
  const max = Math.max(...orden.map((v) => Math.abs(v.contribucion)), 1e-9);
  const suben = orden.filter((v) => v.contribucion > 0).reduce((s, v) => s + v.contribucion, 0);
  const bajan = orden.filter((v) => v.contribucion < 0).reduce((s, v) => s + v.contribucion, 0);

  return (
    <section className="panel aparece" style={{ '--d': '160ms' }} aria-label="Factores de la predicción">
      <header className="panel__cab">
        <span>Factores de la predicción</span>
        <div className="chips" role="group" aria-label="Filtrar factores">
          {FILTROS.map(([id, t]) => (
            <button key={id} type="button" className={filtro === id ? 'chip chip--activo' : 'chip'} onClick={() => { setFiltro(id); setTodas(false); }}>{t}</button>
          ))}
        </div>
      </header>
      <ul className="contribuciones">
        {mostradas.map((v, i) => {
          const sube = v.contribucion > 0;
          return (
            <li key={v.nombre}>
             <button type="button" className="contrib" onClick={() => onDetalle(v.nombre)} aria-label={`Ver detalle de ${v.etiqueta}`}>
              <div className="contrib__nombre">
                <strong>{v.etiqueta}</strong>
                <span className="mono">{valorVariable(v.valor, v.formato)} · {percentil(v.percentil)}</span>
              </div>
              <div className="contrib__eje" aria-hidden="true">
                <div
                  className={`contrib__barra ${sube ? 'contrib__barra--sube' : 'contrib__barra--baja'}`}
                  style={{ [sube ? 'left' : 'right']: '50%', width: `${(Math.abs(v.contribucion) / max) * 50}%`, '--i': i }}
                />
              </div>
              <span className={`contrib__valor mono ${sube ? 'sube' : 'baja'}`}>{signado(v.contribucion)}</span>
             </button>
            </li>
          );
        })}
      </ul>
      {candidatas.length > 10 && (
        <button type="button" className="enlace" onClick={() => setTodas((t) => !t)}>
          {todas ? 'Mostrar solo las 10 principales' : `Mostrar las ${candidatas.length - 10} restantes`}
        </button>
      )}
      {candidatas.length === 0 && <p className="vacio-lista">Ninguna variable en este grupo</p>}
      <dl className="balance">
        <div><dt>Base</dt><dd className="mono">{signado(e.valor_base_logit)}</dd></div>
        <div><dt>Suben</dt><dd className="mono sube">{signado(suben)}</dd></div>
        <div><dt>Bajan</dt><dd className="mono baja">{signado(bajan)}</dd></div>
        <div><dt>Log-odds</dt><dd className="mono">{signado(e.logit)}</dd></div>
      </dl>
    </section>
  );
}

const COLUMNAS = [
  { id: 'etiqueta', texto: 'Variable', clave: (v) => v.etiqueta.toLowerCase(), inicial: 'asc' },
  { id: 'grupo', texto: 'Grupo', clave: (v) => v.grupo, inicial: 'asc' },
  { id: 'valor', texto: 'Valor', clave: (v) => v.valor, num: true },
  { id: 'mediana', texto: 'Mediana panel', clave: (v) => v.mediana_panel, num: true },
  { id: 'percentil', texto: 'Percentil', clave: (v) => v.percentil, num: true },
  { id: 'contribucion', texto: 'Contribución', clave: (v) => Math.abs(v.contribucion), num: true },
];

function TablaVariables({ variables, descripciones, onDetalle }) {
  const [filtro, setFiltro] = useState('');
  const [grupo, setGrupo] = useState('');
  const [orden, setOrden] = useState({ id: 'contribucion', dir: 'desc' });
  const grupos = useMemo(() => [...new Set(variables.map((v) => v.grupo))].sort(), [variables]);

  const filas = useMemo(() => {
    const f = filtro.trim().toLowerCase();
    const col = COLUMNAS.find((c) => c.id === orden.id);
    const lista = variables.filter((v) => (!grupo || v.grupo === grupo) && (!f || `${v.etiqueta} ${v.nombre}`.toLowerCase().includes(f)));
    return lista.sort((a, b) => {
      const x = col.clave(a);
      const y = col.clave(b);
      const c = x < y ? -1 : x > y ? 1 : 0;
      return orden.dir === 'asc' ? c : -c;
    });
  }, [variables, filtro, grupo, orden]);

  const ordenarPor = (c) => setOrden((o) => (o.id === c.id ? { id: c.id, dir: o.dir === 'asc' ? 'desc' : 'asc' } : { id: c.id, dir: c.inicial ?? 'desc' }));

  return (
    <section className="panel aparece" style={{ '--d': '240ms' }} aria-label="Variables de entrada">
      <header className="panel__cab">
        <span>Variables de entrada · 2024 ({filas.length}/{variables.length})</span>
        <div className="herramientas">
          <select value={grupo} onChange={(e) => setGrupo(e.target.value)} aria-label="Filtrar por grupo">
            <option value="">Todos los grupos</option>
            {grupos.map((g) => <option key={g}>{g}</option>)}
          </select>
          <input type="search" value={filtro} onChange={(e) => setFiltro(e.target.value)} placeholder="Filtrar…" aria-label="Filtrar variables" />
        </div>
      </header>
      <div className="tabla-scroll">
        <table>
          <thead>
            <tr>
              {COLUMNAS.map((c) => (
                <th key={c.id} className={c.num ? 'num' : ''} aria-sort={orden.id === c.id ? (orden.dir === 'asc' ? 'ascending' : 'descending') : 'none'}>
                  <button type="button" onClick={() => ordenarPor(c)}>
                    {c.texto}<span className="flecha">{orden.id === c.id ? (orden.dir === 'asc' ? '▲' : '▼') : ''}</span>
                  </button>
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {filas.map((v) => (
              <tr key={v.nombre} className="fila-click" onClick={() => onDetalle(v.nombre)}>
                <td title={descripciones.get(v.nombre)}>
                  <button type="button" className="fila-btn" onClick={(e) => { e.stopPropagation(); onDetalle(v.nombre); }}><strong>{v.etiqueta}</strong></button>
                </td>
                <td>{v.grupo}</td>
                <td className="num mono">
                  {valorVariable(v.valor, v.formato)}
                  {v.formato === 'log' && <small>{montoDesdeLog(v.valor)}</small>}
                </td>
                <td className="num mono">{valorVariable(v.mediana_panel, v.formato)}</td>
                <td className="num mono">{percentil(v.percentil)}</td>
                <td className={`num mono ${v.efecto === 'sube' ? 'sube' : v.efecto === 'baja' ? 'baja' : ''}`}>{signado(v.contribucion)}</td>
              </tr>
            ))}
            {filas.length === 0 && <tr><td colSpan="6" className="vacio-lista">Sin coincidencias</td></tr>}
          </tbody>
        </table>
      </div>
    </section>
  );
}

function FichaTecnica({ r }) {
  const { explicacion: e, modelo: m, prediccion: p } = r;
  return (
    <section className="panel aparece" aria-label="Detalle técnico">
      <header className="panel__cab"><span>Detalle técnico</span></header>
      <dl className="lista-datos lista-datos--cols">
        <div><dt>Modelo</dt><dd>{m.tipo}</dd></div>
        <div><dt>Árboles / variables</dt><dd className="mono">{m.arboles} / {m.variables}</dd></div>
        <div><dt>Datos → objetivo</dt><dd className="mono">{m.anio_datos} → {m.anio_objetivo}</dd></div>
        <div><dt>Log-odds (suma de hojas)</dt><dd className="mono">{e.logit.toFixed(6)}</dd></div>
        <div><dt>Probabilidad</dt><dd className="mono">{p.probabilidad.toFixed(6)}</dd></div>
        <div><dt>Base + Σ SHAP</dt><dd className="mono">{(e.valor_base_logit + e.suma_contribuciones).toFixed(6)}</dd></div>
      </dl>
    </section>
  );
}

const TABS = [
  ['resumen', 'Resumen'],
  ['factores', 'Factores'],
  ['variables', 'Variables'],
  ['tecnico', 'Técnico'],
];
const TAB_PROCESO = ['proceso', 'Datos y proceso'];

/** Para empresas propias no hay resultado real de 2025: se explica qué significa la cifra. */
function PanelPropia({ p }) {
  return (
    <section className="panel aparece" style={{ '--d': '80ms' }} aria-label="Sobre esta estimación">
      <header className="panel__cab"><span>Sobre esta estimación</span></header>
      <p className="nota-panel">Es una estimación del modelo con los datos que ingresaste; no hay un resultado real de 2025 con el cual contrastarla.</p>
      <dl className="lista-datos">
        <div><dt>Riesgo del panel (promedio)</dt><dd className="mono">{porcentaje(p.tasa_base)}</dd></div>
        <div><dt>Esta empresa vs. el panel</dt><dd className="mono">{p.veces_tasa_base >= 10 ? entero(p.veces_tasa_base) : p.veces_tasa_base.toFixed(1).replace('.', ',')}×</dd></div>
      </dl>
    </section>
  );
}

export default function Resultado({ r, meta, onNueva, onRepetir, etiquetaNueva = 'Nueva consulta', etiquetaRepetir = 'Ejecutar de nuevo' }) {
  const propia = r.origen === 'propia';
  const tabs = propia ? [...TABS, TAB_PROCESO] : TABS;
  const [tab, setTab] = useState('resumen');
  const [detalle, setDetalle] = useState(null);
  const infoPorNombre = useMemo(() => new Map((meta?.variables ?? []).map((v) => [v.nombre, v])), [meta]);
  const descripciones = useMemo(() => new Map([...infoPorNombre].map(([k, v]) => [k, v.descripcion])), [infoPorNombre]);
  const p = r.prediccion;
  const vDetalle = detalle && r.explicacion.variables.find((v) => v.nombre === detalle);
  const top3 = r.explicacion.variables.slice(0, 3);

  return (
    <div className="resultado">
      <div className="res-cab aparece">
        <div className="res-cab__id">
          <span className={`etiqueta-sem etiqueta-sem--${p.semaforo}`}>{p.semaforo === 'rojo' ? 'Rojo' : 'Verde'}</span>
          <div>
            <h2>{r.empresa.razon_social}</h2>
            <span className="mono">{propia ? `Empresa propia${r.empresa.nit !== 'sin NIT' ? ` · NIT ${r.empresa.nit}` : ''}` : `NIT ${r.empresa.nit}`}</span>
          </div>
        </div>
        <div className="res-cab__acciones">
          <button type="button" className="boton boton--sec" onClick={onRepetir}>{etiquetaRepetir}</button>
          <button type="button" className="boton boton--primario" onClick={onNueva}>{etiquetaNueva}</button>
        </div>
      </div>

      {propia && <Advertencias avisos={r.pipeline.advertencias} />}

      <div className="tabs" role="tablist" aria-label="Secciones del resultado" style={{ '--n': tabs.length, '--i': tabs.findIndex(([id]) => id === tab) }}>
        {tabs.map(([id, t]) => (
          <button key={id} type="button" role="tab" aria-selected={tab === id} className={tab === id ? 'tab tab--activa' : 'tab'} onClick={() => setTab(id)}>{t}</button>
        ))}
        <i className="tabs__barra" aria-hidden="true" />
      </div>

      <div key={tab} className="tab-contenido" role="tabpanel">
        {tab === 'resumen' && (
          <>
            <div className="res-fila">
              <PanelSemaforo p={p} />
              {r.verificacion ? <PanelContraste v={r.verificacion} corte={p.corte} /> : <PanelPropia p={p} />}
            </div>
            <section className="panel aparece" style={{ '--d': '120ms' }} aria-label="Principales factores">
              <header className="panel__cab"><span>Principales factores</span><button type="button" className="enlace" onClick={() => setTab('factores')}>Ver todos →</button></header>
              <ul className="top-factores">
                {top3.map((v) => (
                  <li key={v.nombre}>
                    <button type="button" onClick={() => setDetalle(v.nombre)} className={`factor factor--${v.efecto}`}>
                      <span className="factor__flecha" aria-hidden="true">{v.efecto === 'sube' ? '▲' : '▼'}</span>
                      <span><strong>{v.etiqueta}</strong><small className="mono">{valorVariable(v.valor, v.formato)} · {percentil(v.percentil)}</small></span>
                      <span className="mono factor__valor">{signado(v.contribucion)}</span>
                    </button>
                  </li>
                ))}
              </ul>
            </section>
          </>
        )}
        {tab === 'factores' && <Contribuciones e={r.explicacion} onDetalle={setDetalle} />}
        {tab === 'variables' && <TablaVariables variables={r.explicacion.variables} descripciones={descripciones} onDetalle={setDetalle} />}
        {tab === 'tecnico' && <FichaTecnica r={r} />}
        {tab === 'proceso' && propia && <ProcesoDatos r={r} onIrA={setTab} />}
      </div>

      {vDetalle && <DetalleVariable v={vDetalle} info={infoPorNombre.get(vDetalle.nombre)} onCerrar={() => setDetalle(null)} />}
    </div>
  );
}

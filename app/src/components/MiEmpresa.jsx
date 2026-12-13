import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { predecirPropia } from '../api.js';
import { CAMPOS, marcarDuplicados, parsearNumero, parsearFecha, parsearTabla, plantillaCsv } from '../miempresa/parser.js';
import catalogo from '../../shared/campos.json' with { type: 'json' };
import PasoProcesando from './PasoProcesando.jsx';
import Resultado from './Resultado.jsx';

const SECCIONES = catalogo.secciones;
const REVISORES = [
  ['00. NO APLICA / SIN OBLIGACIÓN', 'No tiene revisor fiscal / no aplica'],
  ['03. LIMPIO', 'Dictamen limpio'],
  ['02. CON SALVEDAD', 'Con salvedad'],
  ['04. NEGATIVO', 'Negativo'],
  ['01. ABSTENCIÓN DE OPINIÓN', 'Abstención de opinión'],
];
const UNIDADES = [
  ['pesos', 'Pesos'],
  ['miles', 'Miles de pesos'],
  ['millones', 'Millones de pesos'],
];
const CLAVE_BORRADOR = 'siis-borrador-propia';
const MIN_PROCESO_MS = 1100;
const REQUERIDOS = CAMPOS.filter((c) => c.requerido);
const fNum = new Intl.NumberFormat('es-CO', { maximumFractionDigits: 4 });

const VACIO = {
  empresa: { razon_social: '', nit: '', ciiu: '', fecha_constitucion: '', fecha_corte: '2024-12-31', revisor: '00. NO APLICA / SIN OBLIGACIÓN', reexpresados: 'NO', distribuyo_utilidades: 'NO' },
  unidad: 'pesos',
  valores: {},
};

// El borrador vive en sessionStorage: se borra al cerrar la pestaña (son cifras financieras sensibles)
function leerBorrador() {
  try {
    const b = JSON.parse(sessionStorage.getItem(CLAVE_BORRADOR));
    return b ? { ...VACIO, ...b, empresa: { ...VACIO.empresa, ...b.empresa }, valores: b.valores ?? {} } : VACIO;
  } catch {
    return VACIO;
  }
}

const esperar = (ms) => new Promise((ok) => setTimeout(ok, ms));
const sinMovimiento = () => window.matchMedia?.('(prefers-reduced-motion: reduce)').matches;
const formatear = (n) => fNum.format(n);

/** Valida el borrador y arma el cuerpo de la solicitud. Los errores salen por campo. */
function construirSolicitud(b) {
  const errores = {};
  const valores = {};
  for (const c of CAMPOS) {
    const texto = (b.valores[c.id] ?? '').trim();
    const n = parsearNumero(texto);
    if (n === null) {
      valores[c.id] = null;
      if (c.requerido) errores[c.id] = 'Obligatorio';
    } else if (Number.isNaN(n)) errores[c.id] = 'No es un número válido';
    else valores[c.id] = n;
  }
  const e = b.empresa;
  // Las fechas son opcionales: sin constitución el modelo usa la edad mediana del panel (como el script 02)
  const constitucion = e.fecha_constitucion.trim() ? parsearFecha(e.fecha_constitucion) : null;
  const corte = e.fecha_corte.trim() ? parsearFecha(e.fecha_corte) : null;
  if (e.fecha_constitucion.trim() && !constitucion) errores.fecha_constitucion = 'Fecha no válida';
  if (e.fecha_corte.trim() && !corte) errores.fecha_corte = 'Fecha no válida';
  if (constitucion && constitucion < '1900-01-01') errores.fecha_constitucion = 'Fecha no válida';
  if (constitucion && (corte ?? '2024-12-31') < constitucion) errores.fecha_constitucion = 'No puede ser posterior al corte';
  const nit = e.nit.replace(/\D/g, '');
  if (e.nit.trim() && !/^\d{5,12}$/.test(nit)) errores.nit = 'Entre 5 y 12 dígitos';
  return {
    errores,
    cuerpo: {
      unidad: b.unidad,
      empresa: {
        razon_social: e.razon_social.trim() || undefined,
        nit: nit || undefined,
        ciiu: e.ciiu.trim() || undefined,
        fecha_constitucion: constitucion ?? undefined,
        fecha_corte: corte ?? undefined, // vacía: el servidor asume el cierre de 2024
        revisor: e.revisor,
        reexpresados: e.reexpresados,
        distribuyo_utilidades: e.distribuyo_utilidades,
      },
      valores,
    },
  };
}

function Campo({ campo, valor, error, onCambio, onSalir }) {
  const id = `f-${campo.id}`;
  return (
    <div className={`campo-fila ${error ? 'campo-fila--error' : ''}`}>
      <label htmlFor={id}>
        <span>{campo.etiqueta}{campo.requerido && <b className="obligatorio" title="Obligatorio"> *</b>}</span>
        <small id={`${id}-ayuda`}>{campo.ayuda}</small>
      </label>
      <input
        id={id}
        className="mono"
        type="text"
        inputMode="decimal"
        autoComplete="off"
        placeholder={campo.requerido ? 'Obligatorio' : '0'}
        value={valor ?? ''}
        onChange={(e) => onCambio(campo.id, e.target.value)}
        onBlur={() => onSalir(campo.id)}
        aria-invalid={error ? 'true' : undefined}
        aria-describedby={`${id}-ayuda${error ? ` ${id}-error` : ''}`}
        aria-required={campo.requerido || undefined}
      />
      {error && <p id={`${id}-error`} className="campo-error" role="alert">{error}</p>}
    </div>
  );
}

// ---------------------------------------------------------------- pegar o subir desde Excel

const ESTADOS = {
  ok: ['Reconocido', 'ok'],
  aproximada: ['Aproximado: revisa', 'revisar'],
  sin_asignar: ['Sin asignar', 'pendiente'],
  duplicado: ['Repetido: se ignora', 'pendiente'],
  invalido: ['Valor no válido', 'error'],
};

function PegarExcel({ unidadActual, onAplicar, textoInicial = '' }) {
  const [texto, setTexto] = useState(textoInicial);
  const [columna, setColumna] = useState(1);
  const [delimitador, setDelimitador] = useState(null);
  const [asignaciones, setAsignaciones] = useState({}); // índice de fila -> id de campo, o '' para ignorar
  const [errorArchivo, setErrorArchivo] = useState(null);
  const entrada = useRef(null);

  const resultado = useMemo(() => (texto.trim() ? parsearTabla(texto, { columna, delimitador }) : null), [texto, columna, delimitador]);
  const filas = useMemo(() => {
    if (!resultado) return [];
    const copia = resultado.filas.map((f, i) => {
      if (!(i in asignaciones)) return { ...f };
      const id = asignaciones[i] || null;
      return { ...f, id, confianza: id ? 'manual' : null, estado: f.estado === 'invalido' ? 'invalido' : id ? 'ok' : 'sin_asignar' };
    });
    return marcarDuplicados(copia);
  }, [resultado, asignaciones]);

  const aplicables = filas.filter((f) => f.estado === 'ok');
  const cambiarTexto = (t) => { setTexto(t); setAsignaciones({}); };

  const leerArchivo = (archivo) => {
    setErrorArchivo(null);
    if (!archivo) return;
    if (archivo.size > 1_000_000) return setErrorArchivo('El archivo es muy grande (máximo 1 MB).');
    if (!/\.(csv|tsv|txt)$/i.test(archivo.name)) return setErrorArchivo('Sube un archivo .csv, .tsv o .txt. Si tienes un .xlsx, abre el archivo y copia las celdas aquí.');
    const lector = new FileReader();
    lector.onload = () => {
      const t = String(lector.result).replace(/^\ufeff/, '');
      const primera = t.split('\n').find((l) => l.trim()) ?? '';
      setDelimitador(/\.csv$/i.test(archivo.name) && primera.includes(',') && !primera.includes(';') && !primera.includes('\t') ? ',' : null);
      cambiarTexto(t);
    };
    lector.onerror = () => setErrorArchivo('No se pudo leer el archivo.');
    lector.readAsText(archivo, 'utf-8');
  };

  const descargarPlantilla = () => {
    const url = URL.createObjectURL(new Blob([`\ufeff${plantillaCsv()}`], { type: 'text/csv;charset=utf-8' }));
    const a = Object.assign(document.createElement('a'), { href: url, download: 'plantilla-datos-empresa.csv' });
    document.body.append(a);
    a.click();
    a.remove();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  };

  const usados = new Set(filas.filter((f) => f.estado === 'ok').map((f) => f.id));

  return (
    <div className="pegar">
      <div className="pegar__ayuda">
        <p><strong>Copia las celdas de tu Excel</strong> (concepto y valor, una fila por cuenta) y pégalas abajo. También puedes subir un CSV. Reconocemos los nombres habituales de las cuentas; lo que no reconozcamos lo asignas tú.</p>
        <button type="button" className="boton boton--sec" onClick={descargarPlantilla}>Descargar plantilla (CSV)</button>
      </div>

      <label className="pegar__area">
        <span className="sr-only">Datos copiados desde Excel</span>
        <textarea
          value={texto}
          onChange={(e) => { setDelimitador(null); cambiarTexto(e.target.value); }}
          rows={9}
          spellCheck={false}
          placeholder={'Total activos\t20.000.000\nTotal pasivos\t9.000.000\nPatrimonio total\t11.000.000\n…'}
        />
      </label>
      <div className="pegar__barra">
        <input ref={entrada} type="file" accept=".csv,.tsv,.txt,text/csv,text/plain" className="sr-only" id="archivo-csv" onChange={(e) => { leerArchivo(e.target.files?.[0]); e.target.value = ''; }} />
        <label htmlFor="archivo-csv" className="boton boton--sec">Subir archivo CSV</label>
        <label className="pegar__columna">
          Columna de valores
          <select value={columna} onChange={(e) => { setColumna(Number(e.target.value)); setAsignaciones({}); }}>
            <option value={1}>1ª (la primera con números)</option>
            <option value={2}>2ª (p. ej. año anterior)</option>
            <option value={3}>3ª</option>
          </select>
        </label>
        {texto && <button type="button" className="enlace" onClick={() => { cambiarTexto(''); setDelimitador(null); }}>Limpiar</button>}
      </div>
      {errorArchivo && <p className="aviso aviso--error" role="alert">{errorArchivo}</p>}

      {resultado && (
        <section className="pegar__resultado aparece" aria-label="Vista previa de lo interpretado">
          <header className="pegar__resumen">
            <strong>{aplicables.length} de {filas.length} filas listas</strong>
            {resultado.formato === 'horizontal' && <span className="insignia">Formato horizontal</span>}
            {resultado.unidad && resultado.unidad !== unidadActual && (
              <span>Detectamos «cifras en {UNIDADES.find(([k]) => k === resultado.unidad)[1].toLowerCase()}»</span>
            )}
          </header>
          <div className="tabla-scroll">
            <table>
              <thead><tr><th>Texto pegado</th><th className="num">Valor</th><th>Campo del modelo</th><th>Estado</th></tr></thead>
              <tbody>
                {filas.map((f, i) => {
                  const [txt, clase] = ESTADOS[f.estado === 'ok' && f.confianza === 'aproximada' ? 'aproximada' : f.estado];
                  return (
                    <tr key={i} className={`pegar-fila pegar-fila--${clase}`}>
                      <td>{f.etiqueta}</td>
                      <td className="num mono">{f.valor === null ? '—' : formatear(f.valor)}</td>
                      <td>
                        <select
                          value={f.id ?? ''}
                          onChange={(e) => setAsignaciones((a) => ({ ...a, [i]: e.target.value }))}
                          aria-label={`Campo para «${f.etiqueta}»`}
                          disabled={f.estado === 'invalido'}
                        >
                          <option value="">— Ignorar —</option>
                          {CAMPOS.map((c) => (
                            <option key={c.id} value={c.id} disabled={usados.has(c.id) && f.id !== c.id}>{c.etiqueta}{c.requerido ? ' *' : ''}</option>
                          ))}
                        </select>
                      </td>
                      <td><span className={`estado-fila estado-fila--${clase}`}>{txt}</span></td>
                    </tr>
                  );
                })}
                {filas.length === 0 && <tr><td colSpan="4" className="vacio-lista">No encontramos filas con concepto y valor numérico.</td></tr>}
              </tbody>
            </table>
          </div>
          {resultado.ignoradas.length > 0 && (
            <details className="pegar__ignoradas">
              <summary>{resultado.ignoradas.length} líneas sin valor numérico (encabezados u otros textos)</summary>
              <ul>{resultado.ignoradas.slice(0, 40).map((l, i) => <li key={i} className="mono">{l}</li>)}</ul>
            </details>
          )}
          {Object.keys(resultado.identidad).length > 0 && (
            <p className="pegar__identidad">También encontramos: {Object.entries(resultado.identidad).map(([k, v]) => <span key={k} className="insignia">{k.replace('_', ' ')}: {v}</span>)}</p>
          )}
          <div className="pegar__aplicar">
            <button
              type="button"
              className="boton boton--primario"
              disabled={aplicables.length === 0 && Object.keys(resultado.identidad).length === 0}
              onClick={() => onAplicar({ filas: aplicables, identidad: resultado.identidad, unidad: resultado.unidad })}
            >
              Usar estos datos en la encuesta <span aria-hidden="true">→</span>
            </button>
          </div>
        </section>
      )}
    </div>
  );
}

// ---------------------------------------------------------------- vista principal

export default function MiEmpresa({ meta, resultado, guardadoEn, onResultado, onGuardar, onVolverAFormulario }) {
  const [borrador, setBorrador] = useState(leerBorrador);
  const [pestana, setPestana] = useState('encuesta');
  const [errores, setErrores] = useState({});
  const [errorGeneral, setErrorGeneral] = useState(null);
  const [procesando, setProcesando] = useState(false);
  const [completo, setCompleto] = useState(false);
  const [aviso, setAviso] = useState(null);
  const [cargandoEjemplo, setCargandoEjemplo] = useState(false);
  const [textoEjemplo, setTextoEjemplo] = useState('');
  const [versionEjemplo, setVersionEjemplo] = useState(0); // fuerza a recargar el área de pegado aunque ya esté abierta

  useEffect(() => {
    try { sessionStorage.setItem(CLAVE_BORRADOR, JSON.stringify(borrador)); } catch { /* sin almacenamiento: se trabaja en memoria */ }
  }, [borrador]);

  const cambiarEmpresa = (k, v) => setBorrador((b) => ({ ...b, empresa: { ...b.empresa, [k]: v } }));
  const cambiarValor = useCallback((id, v) => {
    setBorrador((b) => ({ ...b, valores: { ...b.valores, [id]: v } }));
    setErrores((e) => (e[id] ? { ...e, [id]: undefined } : e));
  }, []);
  // Al salir de un campo con un número válido lo dejamos con separador de miles
  const formatearAlSalir = useCallback((id) => {
    setBorrador((b) => {
      const n = parsearNumero(b.valores[id]);
      return typeof n === 'number' && !Number.isNaN(n) ? { ...b, valores: { ...b.valores, [id]: formatear(n) } } : b;
    });
  }, []);

  const estaListo = (c) => {
    const n = parsearNumero(borrador.valores[c.id]);
    return n !== null && !Number.isNaN(n);
  };
  const requeridosListos = REQUERIDOS.filter(estaListo).length;
  const totalRequeridos = REQUERIDOS.length;
  const listos = requeridosListos;

  const calcular = useCallback(async () => {
    const { errores: errs, cuerpo } = construirSolicitud(borrador);
    setErrorGeneral(null);
    setErrores(errs);
    const primero = Object.keys(errs).find((k) => errs[k]);
    if (primero) {
      setPestana('encuesta');
      requestAnimationFrame(() => document.getElementById(CAMPOS.some((c) => c.id === primero) ? `f-${primero}` : `e-${primero}`)?.focus());
      return;
    }
    setProcesando(true);
    setCompleto(false);
    const t0 = performance.now();
    try {
      const r = await predecirPropia(cuerpo);
      if (!sinMovimiento()) await esperar(Math.max(0, MIN_PROCESO_MS - (performance.now() - t0)));
      setCompleto(true);
      if (!sinMovimiento()) await esperar(450);
      onGuardar(r);
      onResultado(r);
    } catch (e) {
      const campoErr = e.faltan ? Object.fromEntries(e.faltan.map((id) => [id, 'Obligatorio'])) : e.campo ? { [e.campo]: e.message } : {};
      setErrores(campoErr);
      setErrorGeneral(e.message);
    } finally {
      setProcesando(false);
    }
  }, [borrador, onGuardar, onResultado]);

  // Carga el CSV de ejemplo en la pestaña "Pegar", como si lo hubieras copiado de Excel
  const cargarEjemplo = async () => {
    setCargandoEjemplo(true);
    setErrorGeneral(null);
    try {
      const r = await fetch('/ejemplos/ejemplo-empresa-riesgo-alto.csv');
      if (!r.ok) throw new Error('No se pudo cargar el ejemplo');
      setTextoEjemplo((await r.text()).replace(/^\ufeff/, ''));
      setVersionEjemplo((v) => v + 1);
      setPestana('pegar');
    } catch (e) {
      setErrorGeneral(e.message);
    } finally {
      setCargandoEjemplo(false);
    }
  };

  const aplicarPegado = ({ filas, identidad, unidad }) => {
    setBorrador((b) => {
      const valores = { ...b.valores };
      for (const f of filas) valores[f.id] = formatear(f.valor);
      const empresa = { ...b.empresa };
      for (const [k, v] of Object.entries(identidad)) if (k in empresa) empresa[k] = v;
      return { ...b, valores, empresa, unidad: unidad ?? b.unidad };
    });
    setErrores({});
    setAviso(`Se cargaron ${filas.length} campos${unidad ? ` y la unidad (${UNIDADES.find(([k]) => k === unidad)[1].toLowerCase()})` : ''}. Revísalos en la encuesta y completa lo que falte.`);
    setPestana('encuesta');
  };

  const borrarTodo = () => {
    if (!window.confirm('¿Borrar todos los datos de esta empresa de este navegador?')) return;
    sessionStorage.removeItem(CLAVE_BORRADOR);
    setBorrador(VACIO);
    setErrores({});
    setAviso(null);
  };

  if (procesando) return <PasoProcesando empresa={{ razon_social: borrador.empresa.razon_social || 'Mi empresa' }} meta={meta} completo={completo} />;

  if (resultado) {
    return (
      <>
        {guardadoEn && <p className="aviso aviso--info">Resultado guardado · {new Intl.DateTimeFormat('es-CO', { dateStyle: 'medium', timeStyle: 'short' }).format(new Date(guardadoEn))}</p>}
        <Resultado r={resultado} meta={meta} onNueva={onVolverAFormulario} onRepetir={calcular} etiquetaNueva="Editar datos" etiquetaRepetir="Recalcular" />
      </>
    );
  }

  const e = borrador.empresa;
  return (
    <div className="mi-empresa">
      <section className="panel panel--buscador paso-hero aparece" aria-labelledby="t-mi">
        <p className="etiqueta">Tu empresa</p>
        <h2 id="t-mi" tabIndex={-1}>Evalúa los estados financieros de tu empresa</h2>
        <p className="mi-privacidad">
          Ingresa las cifras tal como las tienes. Pasan por los mismos pasos que los datos del dataset (limpieza → ratios → modelo).
        </p>
        <div className="ejemplo-rapido">
          <span><strong>¿Primera vez?</strong> Prueba con una empresa ficticia que el modelo marca en rojo.</span>
          <button type="button" className="boton boton--sec" onClick={cargarEjemplo} disabled={cargandoEjemplo}>{cargandoEjemplo ? 'Cargando…' : 'Cargar ejemplo'}</button>
          <a className="enlace" href="/ejemplos/ejemplo-empresa-riesgo-alto.xlsx" download>Descargar Excel</a>
        </div>
        <div className="tabs tabs--chicas" role="tablist" aria-label="Forma de ingresar los datos" style={{ '--n': 2, '--i': pestana === 'encuesta' ? 0 : 1 }}>
          <button type="button" role="tab" aria-selected={pestana === 'encuesta'} className={pestana === 'encuesta' ? 'tab tab--activa' : 'tab'} onClick={() => setPestana('encuesta')}>Encuesta</button>
          <button type="button" role="tab" aria-selected={pestana === 'pegar'} className={pestana === 'pegar' ? 'tab tab--activa' : 'tab'} onClick={() => setPestana('pegar')}>Pegar o subir desde Excel</button>
          <i className="tabs__barra" aria-hidden="true" />
        </div>
      </section>

      <section className="panel obligatorios aparece" style={{ '--d': '40ms' }} aria-label="Datos obligatorios">
        <header className="panel__cab">
          <span>Solo {totalRequeridos} datos son obligatorios</span>
          <span className="mono">{listos}/{totalRequeridos}</span>
        </header>
        <ul className="obligatorios__lista">
          {REQUERIDOS.map((c) => (
            <li key={c.id}>
              <button
                type="button"
                className={`chip-obl ${estaListo(c) ? 'chip-obl--listo' : ''}`}
                onClick={() => { setPestana('encuesta'); requestAnimationFrame(() => { const el = document.getElementById(`f-${c.id}`); el?.scrollIntoView({ block: 'center', behavior: 'smooth' }); el?.focus({ preventScroll: true }); }); }}
              >
                <i aria-hidden="true">{estaListo(c) ? '✓' : ''}</i>{c.etiqueta}
              </button>
            </li>
          ))}
        </ul>
        <p className="nota-panel">Lo demás es opcional: lo que dejes vacío se toma como 0, igual que hace el script de limpieza con los datos del dataset.</p>
      </section>

      {aviso && <p className="aviso aviso--info" role="status">{aviso}</p>}
      {errorGeneral && <p className="aviso aviso--error" role="alert">{errorGeneral}</p>}

      {pestana === 'pegar' ? (
        <section className="panel aparece" aria-label="Pegar o subir datos">
          <header className="panel__cab"><span>Pegar o subir desde Excel</span></header>
          <PegarExcel key={versionEjemplo} unidadActual={borrador.unidad} onAplicar={aplicarPegado} textoInicial={textoEjemplo} />
        </section>
      ) : (
        <>
          <section className="panel aparece" aria-label="Datos de la empresa">
            <header className="panel__cab"><span>Datos de la empresa</span></header>
            <div className="encuesta-grid">
              <div className="campo-fila">
                <label htmlFor="e-razon_social"><span>Razón social</span></label>
                <input id="e-razon_social" type="text" maxLength={120} value={e.razon_social} onChange={(x) => cambiarEmpresa('razon_social', x.target.value)} placeholder="Mi empresa" />
              </div>
              <div className={`campo-fila ${errores.nit ? 'campo-fila--error' : ''}`}>
                <label htmlFor="e-nit"><span>NIT</span></label>
                <input id="e-nit" className="mono" type="text" inputMode="numeric" maxLength={14} value={e.nit} onChange={(x) => cambiarEmpresa('nit', x.target.value)} aria-invalid={errores.nit ? 'true' : undefined} />
                {errores.nit && <p className="campo-error" role="alert">{errores.nit}</p>}
              </div>
              <div className="campo-fila">
                <label htmlFor="e-ciiu"><span>Actividad económica</span></label>
                <input id="e-ciiu" type="text" maxLength={200} value={e.ciiu} onChange={(x) => cambiarEmpresa('ciiu', x.target.value)} />
              </div>
              <div className={`campo-fila ${errores.fecha_constitucion ? 'campo-fila--error' : ''}`}>
                <label htmlFor="e-fecha_constitucion"><span>Fecha de constitución</span></label>
                <input id="e-fecha_constitucion" type="date" min="1900-01-01" max="2100-12-31" value={e.fecha_constitucion} onChange={(x) => cambiarEmpresa('fecha_constitucion', x.target.value)} aria-invalid={errores.fecha_constitucion ? 'true' : undefined} />
                {errores.fecha_constitucion && <p className="campo-error" role="alert">{errores.fecha_constitucion}</p>}
              </div>
              <div className={`campo-fila ${errores.fecha_corte ? 'campo-fila--error' : ''}`}>
                <label htmlFor="e-fecha_corte"><span>Fecha de corte</span></label>
                <input id="e-fecha_corte" type="date" value={e.fecha_corte} onChange={(x) => cambiarEmpresa('fecha_corte', x.target.value)} aria-invalid={errores.fecha_corte ? 'true' : undefined} />
                {errores.fecha_corte && <p className="campo-error" role="alert">{errores.fecha_corte}</p>}
              </div>
              <div className="campo-fila">
                <label htmlFor="e-revisor"><span>Concepto del revisor fiscal</span></label>
                <select id="e-revisor" value={e.revisor} onChange={(x) => cambiarEmpresa('revisor', x.target.value)}>
                  {REVISORES.map(([v, t]) => <option key={v} value={v}>{t}</option>)}
                </select>
              </div>
              <div className="campo-fila">
                <label htmlFor="e-reexpresados"><span>¿Estados financieros reexpresados?</span></label>
                <select id="e-reexpresados" value={e.reexpresados} onChange={(x) => cambiarEmpresa('reexpresados', x.target.value)}><option value="NO">No</option><option value="SI">Sí</option></select>
              </div>
              <div className="campo-fila">
                <label htmlFor="e-distribuyo"><span>¿Se aprobó distribuir utilidades?</span></label>
                <select id="e-distribuyo" value={e.distribuyo_utilidades} onChange={(x) => cambiarEmpresa('distribuyo_utilidades', x.target.value)}><option value="NO">No</option><option value="SI">Sí</option></select>
              </div>
            </div>
          </section>

          <section className="panel aparece" style={{ '--d': '60ms' }} aria-label="Unidad de las cifras">
            <header className="panel__cab"><span>Unidad de las cifras</span></header>
            <div className="chips" role="radiogroup" aria-label="Unidad de las cifras">
              {UNIDADES.map(([v, t]) => (
                <button key={v} type="button" role="radio" aria-checked={borrador.unidad === v} className={borrador.unidad === v ? 'chip chip--activo' : 'chip'} onClick={() => setBorrador((b) => ({ ...b, unidad: v }))}>{t}</button>
              ))}
            </div>
            <p className="nota-panel">Todas las cifras de abajo van en esta unidad. Los ratios no dependen de ella, pero el modelo usa el tamaño de la empresa (en miles de pesos).</p>
          </section>

          {SECCIONES.map((sec, k) => (
            <details key={sec.id} className="panel seccion-form aparece" style={{ '--d': `${(k + 2) * 60}ms` }} open={sec.id !== 'notas'}>
              <summary>
                <span>{sec.titulo}</span>
                <small>{sec.subtitulo}</small>
              </summary>
              <div className="encuesta-grid encuesta-grid--cifras">
                {CAMPOS.filter((c) => c.seccion === sec.id).map((c) => (
                  <Campo key={c.id} campo={c} valor={borrador.valores[c.id]} error={errores[c.id]} onCambio={cambiarValor} onSalir={formatearAlSalir} />
                ))}
              </div>
            </details>
          ))}
        </>
      )}

      <div className="barra-calcular" role="region" aria-label="Calcular">
        <div className="barra-calcular__progreso">
          <strong className="mono">{listos}/{totalRequeridos}</strong>
          <span>obligatorios completos</span>
          <i className="barra-calcular__pista"><i style={{ width: `${(listos / totalRequeridos) * 100}%` }} /></i>
        </div>
        <button type="button" className="boton boton--sec boton--peligro" onClick={borrarTodo}>Borrar datos</button>
        <button type="button" className="boton boton--primario boton--grande" onClick={calcular}>Calcular riesgo <span aria-hidden="true">→</span></button>
      </div>
    </div>
  );
}

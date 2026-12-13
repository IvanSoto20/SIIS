import { useCallback, useEffect, useRef, useState } from 'react';
import { obtenerEjemplo, obtenerMeta, obtenerPerfil, predecir } from './api.js';
import Historial from './components/Historial.jsx';
import MiEmpresa from './components/MiEmpresa.jsx';
import Navegacion from './components/Navegacion.jsx';
import Pasos from './components/Pasos.jsx';
import PasoBuscar from './components/PasoBuscar.jsx';
import PasoProcesando from './components/PasoProcesando.jsx';
import PerfilEmpresa from './components/PerfilEmpresa.jsx';
import Resultado from './components/Resultado.jsx';
import SobreModelo from './components/SobreModelo.jsx';
import { entero, porcentaje } from './format.js';
import useHistorial from './useHistorial.js';

const formatoFecha = new Intl.DateTimeFormat('es-CO', { dateStyle: 'medium', timeStyle: 'short' });
const TITULOS = { prediccion: 'Predicción de insolvencia', miempresa: 'Mi empresa', historial: 'Historial de predicciones', modelo: 'Modelo y desempeño' };
const CLAVE_MENU = 'siis-menu-colapsado';
const MIN_PROCESO_MS = 1100; // el paso 3 se muestra al menos este tiempo para que se lea el avance

const esperar = (ms) => new Promise((ok) => setTimeout(ok, ms));
const sinMovimiento = () => window.matchMedia?.('(prefers-reduced-motion: reduce)').matches;

export default function App() {
  const [vista, setVista] = useState('prediccion');
  const [meta, setMeta] = useState(null);
  const [errorMeta, setErrorMeta] = useState(null);
  const [paso, setPaso] = useState(1);
  const [dir, setDir] = useState('avanza');
  const [perfil, setPerfil] = useState(null);
  const [resultado, setResultado] = useState(null);
  const [guardadoEn, setGuardadoEn] = useState(null); // fecha ISO si el resultado viene del historial
  const [claveResultado, setClaveResultado] = useState(0);
  const [completo, setCompleto] = useState(false);
  const [miResultado, setMiResultado] = useState(null); // resultado de la empresa propia
  const [miGuardadoEn, setMiGuardadoEn] = useState(null);
  const [cargandoPerfil, setCargandoPerfil] = useState(false);
  const [error, setError] = useState(null);
  const [colapsado, setColapsado] = useState(() => localStorage.getItem(CLAVE_MENU) === '1');
  const historial = useHistorial();
  const inputRef = useRef(null);
  const enfocar = useRef(false);

  useEffect(() => {
    obtenerMeta().then(setMeta).catch((e) => setErrorMeta(e.message));
  }, []);

  const irPaso = useCallback(
    (n) => {
      setDir(n >= paso ? 'avanza' : 'retrocede');
      setPaso(n);
    },
    [paso],
  );

  const alternarMenu = () =>
    setColapsado((c) => {
      localStorage.setItem(CLAVE_MENU, c ? '0' : '1');
      return !c;
    });

  // Atajo "/" : ir al buscador
  useEffect(() => {
    const tecla = (e) => {
      const el = e.target;
      if (e.key !== '/' || e.ctrlKey || e.metaKey || el.closest?.('input, textarea, select, [contenteditable]')) return;
      e.preventDefault();
      if (vista === 'prediccion' && paso === 1) inputRef.current?.focus();
      else {
        enfocar.current = true;
        setVista('prediccion');
        irPaso(1);
      }
    };
    document.addEventListener('keydown', tecla);
    return () => document.removeEventListener('keydown', tecla);
  }, [vista, paso, irPaso]);

  useEffect(() => {
    if (enfocar.current && vista === 'prediccion' && paso === 1) {
      enfocar.current = false;
      inputRef.current?.focus();
    }
  }, [vista, paso]);

  const seleccionar = useCallback(
    async (nit) => {
      setError(null);
      setCargandoPerfil(true);
      try {
        const p = await obtenerPerfil(nit);
        setPerfil(p);
        setResultado(null);
        setGuardadoEn(null);
        setCompleto(false);
        irPaso(2);
      } catch (e) {
        setError(e.message);
      } finally {
        setCargandoPerfil(false);
      }
    },
    [irPaso],
  );

  const alAzar = useCallback(async () => {
    try {
      await seleccionar((await obtenerEjemplo()).nit);
    } catch (e) {
      setError(e.message);
    }
  }, [seleccionar]);

  const ejecutar = useCallback(async () => {
    if (!perfil) return;
    setError(null);
    setCompleto(false);
    irPaso(3);
    const t0 = performance.now();
    try {
      const r = await predecir(perfil.nit);
      if (!sinMovimiento()) await esperar(Math.max(0, MIN_PROCESO_MS - (performance.now() - t0)));
      setCompleto(true);
      if (!sinMovimiento()) await esperar(450);
      historial.agregar(r);
      setResultado(r);
      setGuardadoEn(null);
      setClaveResultado((k) => k + 1);
      setDir('avanza');
      setPaso(4);
    } catch (e) {
      setError(e.message);
      setDir('retrocede');
      setPaso(2);
    }
  }, [perfil, historial, irPaso]);

  const nuevaConsulta = useCallback(() => {
    setPerfil(null);
    setResultado(null);
    setGuardadoEn(null);
    setError(null);
    enfocar.current = true;
    irPaso(1);
  }, [irPaso]);

  const abrirDelHistorial = useCallback(
    (item) => {
      setError(null);
      if (item.resultado.origen === 'propia') {
        setMiResultado(item.resultado);
        setMiGuardadoEn(item.fecha);
        setVista('miempresa');
        return;
      }
      setPerfil(item.resultado.empresa);
      setResultado(item.resultado);
      setGuardadoEn(item.fecha);
      setClaveResultado((k) => k + 1);
      setVista('prediccion');
      setDir('avanza');
      setPaso(4);
    },
    [],
  );

  const irDesdeFlujo = (n) => {
    if ((n === 2 && !perfil) || (n === 4 && !resultado) || n === 3) return;
    irPaso(n);
  };

  const flujo = {
    paso,
    hayPerfil: !!perfil,
    hayResultado: !!resultado,
    semaforo: resultado?.prediccion.semaforo,
    onIr: irDesdeFlujo,
  };

  return (
    <div className={`app ${colapsado ? 'app--colapsado' : ''}`}>
      <Navegacion
        vista={vista}
        onCambiar={setVista}
        items={historial.items}
        colapsado={colapsado}
        onColapsar={alternarMenu}
        flujo={flujo}
        onAbrirReciente={abrirDelHistorial}
      />

      <div className="contenido">
        <header className="topbar">
          <h1>
            {TITULOS[vista]}
            {vista === 'prediccion' && <span className="topbar__paso mono">Paso {paso}/4</span>}
          </h1>
          {meta && (
            <ul className="topbar__datos">
              <li><span>Panel</span><b className="mono">{entero(meta.n_empresas)}</b></li>
              <li><span>Corte</span><b className="mono">{porcentaje(meta.corte, 0)}</b></li>
              <li><span>Datos</span><b className="mono">2024 → 2025</b></li>
            </ul>
          )}
        </header>

        <main className="vista">
          {errorMeta && <p className="aviso aviso--error">No se pudo cargar la información del modelo: {errorMeta}</p>}

          {vista === 'prediccion' && (
            <>
              <Pasos {...flujo} clase="pasos--movil" />
              {error && <p className="aviso aviso--error" role="alert">{error}</p>}
              {cargandoPerfil && <div className="esqueleto" aria-busy="true" />}
              <div key={`${paso}-${claveResultado}`} className={`paso paso--${dir}`}>
                {paso === 1 && (
                  <PasoBuscar
                    onSeleccionar={seleccionar}
                    onAlAzar={alAzar}
                    perfilActual={perfil}
                    onContinuar={() => irPaso(resultado ? 4 : 2)}
                    recientes={historial.items}
                    onAbrirReciente={abrirDelHistorial}
                    inputRef={inputRef}
                    onMiEmpresa={() => setVista('miempresa')}
                  />
                )}
                {paso === 2 && perfil && <PerfilEmpresa perfil={perfil} onPredecir={ejecutar} onVolver={() => irPaso(1)} hayResultado={!!resultado} />}
                {paso === 3 && perfil && <PasoProcesando empresa={perfil} meta={meta} completo={completo} />}
                {paso === 4 && resultado && (
                  <>
                    {guardadoEn && <p className="aviso aviso--info">Resultado guardado · {formatoFecha.format(new Date(guardadoEn))}</p>}
                    <Resultado r={resultado} meta={meta} onNueva={nuevaConsulta} onRepetir={ejecutar} />
                  </>
                )}
              </div>
            </>
          )}

          {vista === 'miempresa' && (
            <MiEmpresa
              meta={meta}
              resultado={miResultado}
              guardadoEn={miGuardadoEn}
              onResultado={(r) => { setMiResultado(r); setMiGuardadoEn(null); }}
              onGuardar={historial.agregar}
              onVolverAFormulario={() => { setMiResultado(null); setMiGuardadoEn(null); }}
            />
          )}

          {vista === 'historial' && (
            <Historial items={historial.items} maximo={historial.maximo} onVer={abrirDelHistorial} onEliminar={historial.eliminar} onVaciar={historial.vaciar} />
          )}

          {vista === 'modelo' && (meta ? <SobreModelo meta={meta} /> : <div className="esqueleto" aria-busy="true" />)}
        </main>

        <footer className="pie">Semáforo de insolvencia 2026</footer>
      </div>
    </div>
  );
}

import Buscador from './Buscador.jsx';
import { porcentaje } from '../format.js';

export default function PasoBuscar({ onSeleccionar, onAlAzar, perfilActual, onContinuar, recientes, onAbrirReciente, inputRef, onMiEmpresa }) {
  return (
    <div className="paso-contenido">
      <section className="panel panel--buscador paso-hero">
        <p className="etiqueta">Paso 1 de 4</p>
        <h2>¿Qué empresa quieres consultar?</h2>
        <Buscador onSeleccionar={onSeleccionar} onAlAzar={onAlAzar} seleccionado={perfilActual?.nit} inputRef={inputRef} />
        {perfilActual && (
          <button type="button" className="continuar" onClick={onContinuar}>
            <span>Continuar con <strong>{perfilActual.razon_social}</strong></span>
            <span aria-hidden="true">→</span>
          </button>
        )}
      </section>

      <button type="button" className="tarjeta-propia" onClick={onMiEmpresa}>
        <span className="tarjeta-propia__icono" aria-hidden="true">
          <svg viewBox="0 0 24 24" width="22" height="22" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round"><path d="M4 21V5l8-3 8 3v16" /><path d="M9 21v-5h6v5" /></svg>
        </span>
        <span>
          <strong>¿Quieres evaluar tu propia empresa?</strong>
          <small>Ingresa tus estados financieros con una encuesta o pegándolos desde Excel.</small>
        </span>
        <span aria-hidden="true">→</span>
      </button>

      {recientes.length > 0 && (
        <section aria-label="Consultadas recientemente">
          <p className="etiqueta bloque-titulo">Consultadas recientemente</p>
          <ul className="tarjetas-rec">
            {recientes.slice(0, 6).map((i, k) => {
              const { empresa, prediccion } = i.resultado;
              return (
                <li key={i.id} style={{ '--d': `${k * 50}ms` }} className="aparece">
                  <button type="button" onClick={() => onAbrirReciente(i)} className={`rec rec--${prediccion.semaforo}`}>
                    <span className="rec__nombre">{empresa.razon_social}</span>
                    <span className="mono rec__prob">{porcentaje(prediccion.probabilidad)}</span>
                    <span className="rec__nit mono">{empresa.nit}</span>
                  </button>
                </li>
              );
            })}
          </ul>
        </section>
      )}
    </div>
  );
}

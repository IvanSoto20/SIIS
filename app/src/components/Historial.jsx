import { useMemo, useState } from 'react';
import { entero, porcentaje } from '../format.js';

const formatoFecha = new Intl.DateTimeFormat('es-CO', { dateStyle: 'medium', timeStyle: 'short' });

export default function Historial({ items, maximo, onVer, onEliminar, onVaciar }) {
  const [filtro, setFiltro] = useState('todos');
  const rojos = items.filter((i) => i.resultado.prediccion.semaforo === 'rojo').length;
  const visibles = useMemo(
    () => (filtro === 'todos' ? items : items.filter((i) => i.resultado.prediccion.semaforo === filtro)),
    [items, filtro],
  );

  if (items.length === 0) {
    return <div className="vacio aparece"><p>Sin predicciones guardadas.</p></div>;
  }

  const chip = (id, texto) => (
    <button type="button" className={filtro === id ? 'chip chip--activo' : 'chip'} onClick={() => setFiltro(id)}>{texto}</button>
  );

  return (
    <section className="panel aparece" aria-label="Historial de predicciones">
      <header className="panel__cab">
        <span>{entero(items.length)} de {maximo} casos · <span className="baja">{entero(items.length - rojos)} verde</span> · <span className="sube">{entero(rojos)} rojo</span></span>
        <div className="herramientas">
          <div className="chips" role="group" aria-label="Filtrar por semáforo">
            {chip('todos', 'Todos')}{chip('rojo', 'Rojo')}{chip('verde', 'Verde')}
          </div>
          <button type="button" className="boton boton--sec boton--peligro" onClick={() => window.confirm('¿Borrar todo el historial de este navegador?') && onVaciar()}>Vaciar</button>
        </div>
      </header>
      <div className="tabla-scroll tabla-scroll--libre">
        <table className="tabla-historial">
          <thead>
            <tr>
              <th>Semáforo</th><th>Empresa</th><th>NIT</th><th>Fecha</th>
              <th className="num">Probabilidad</th><th>Real 2025</th><th />
            </tr>
          </thead>
          <tbody>
            {visibles.map((i) => {
              const { empresa, prediccion, verificacion } = i.resultado;
              const quiebra = verificacion?.resultado_real_2025.quiebra;
              return (
                <tr key={i.id}>
                  <td><span className={`etiqueta-sem etiqueta-sem--${prediccion.semaforo}`}>{prediccion.semaforo === 'rojo' ? 'Rojo' : 'Verde'}</span></td>
                  <td><strong>{empresa.razon_social}</strong>{i.resultado.origen === 'propia' && <span className="insignia">Mi empresa</span>}</td>
                  <td className="mono">{empresa.nit}</td>
                  <td className="mono">{formatoFecha.format(new Date(i.fecha))}</td>
                  <td className="num mono">{porcentaje(prediccion.probabilidad)}</td>
                  <td className={quiebra ? 'sube' : 'baja'}>{verificacion ? (quiebra ? 'Quebró' : 'Sana') : <span className="tenue">—</span>}</td>
                  <td className="acciones">
                    <button type="button" className="boton boton--sec" onClick={() => onVer(i)}>Ver</button>
                    <button type="button" className="boton boton--sec boton--peligro" onClick={() => onEliminar(i.id)} aria-label={`Eliminar ${empresa.razon_social} del historial`}>Quitar</button>
                  </td>
                </tr>
              );
            })}
            {visibles.length === 0 && <tr><td colSpan="7" className="vacio-lista">Sin casos con ese semáforo</td></tr>}
          </tbody>
        </table>
      </div>
    </section>
  );
}

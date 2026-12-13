import { CAMPOS } from '../miempresa/parser.js';
import { nombreCampo, textoAjuste } from '../miempresa/textos.js';
import { porcentaje } from '../format.js';

const f = new Intl.NumberFormat('es-CO', { maximumFractionDigits: 2 });
const SECCIONES = { balance: 'Estado de situación financiera', resultados: 'Estado de resultados', flujo: 'Flujo de efectivo', notas: 'Notas' };

/** Muestra cómo pasaron los datos propios por el mismo recorrido que los del dataset. */
export default function ProcesoDatos({ r, onIrA }) {
  const { pipeline: p, prediccion, modelo } = r;
  const cambios = p.ajustes.filter((a) => a.codigo !== 'imputado_cero' || a.campos.length);

  return (
    <div className="proceso-datos">
      <ol className="etapas-datos">
        <li className="aparece" style={{ '--d': '0ms' }}>
          <span className="etapas-datos__n mono">1</span>
          <div>
            <h3>Datos crudos</h3>
            <p>Lo que ingresaste, convertido a miles de pesos (la unidad de los reportes del SIIS). Unidad elegida: <strong>{p.unidad === 'miles' ? 'miles de pesos' : p.unidad === 'millones' ? 'millones de pesos' : 'pesos'}</strong>. Cierre: <span className="mono">{p.fecha_corte}</span>.</p>
          </div>
        </li>
        <li className="aparece" style={{ '--d': '70ms' }}>
          <span className="etapas-datos__n mono">2</span>
          <div>
            <h3>Limpieza <code>02_limpieza_2024</code></h3>
            {cambios.length === 0 ? <p>Sin correcciones: los datos entraron tal cual.</p> : (
              <ul className="etapas-datos__lista">{cambios.map((a, i) => <li key={`${a.codigo}-${i}`}>{textoAjuste(a)}</li>)}</ul>
            )}
          </div>
        </li>
        <li className="aparece" style={{ '--d': '140ms' }}>
          <span className="etapas-datos__n mono">3</span>
          <div>
            <h3>Ratios <code>03_ratios_2024</code> y <code>04_modelo</code></h3>
            <p>Se calcularon las {modelo.variables} variables del modelo (edad: <span className="mono">{p.edad_anios.toFixed(1).replace('.', ',')} años</span>).{' '}
              <button type="button" className="enlace" onClick={() => onIrA('variables')}>Ver las variables →</button></p>
          </div>
        </li>
        <li className="aparece" style={{ '--d': '210ms' }}>
          <span className="etapas-datos__n mono">4</span>
          <div>
            <h3>Modelo LightGBM</h3>
            <p>{modelo.arboles} árboles dieron una probabilidad de <strong className="mono">{porcentaje(prediccion.probabilidad)}</strong> y el semáforo quedó en <strong>{prediccion.semaforo}</strong> (corte {porcentaje(prediccion.corte, 0)}).</p>
          </div>
        </li>
      </ol>

      <section className="panel aparece" style={{ '--d': '240ms' }} aria-label="Datos antes y después de la limpieza">
        <header className="panel__cab"><span>Datos antes y después de la limpieza</span><span className="mono">miles de COP</span></header>
        <div className="tabla-scroll">
          <table>
            <thead><tr><th>Campo</th><th className="num">Ingresado</th><th className="num">Después de limpiar</th></tr></thead>
            <tbody>
              {Object.entries(SECCIONES).map(([sec, titulo]) => (
                <FilasSeccion key={sec} titulo={titulo} campos={CAMPOS.filter((c) => c.seccion === sec)} entradas={p.entradas} limpios={p.limpios} />
              ))}
            </tbody>
          </table>
        </div>
      </section>
    </div>
  );
}

function FilasSeccion({ titulo, campos, entradas, limpios }) {
  return (
    <>
      <tr className="fila-seccion"><th colSpan="3">{titulo}</th></tr>
      {campos.map((c) => {
        const a = entradas[c.id];
        const b = limpios[c.id];
        const cambio = a === undefined ? b !== 0 : Math.abs(a - b) > 1e-9;
        return (
          <tr key={c.id} className={cambio ? 'fila-cambio' : ''}>
            <td>{nombreCampo(c.id)}</td>
            <td className="num mono">{a === undefined ? <span className="tenue">—</span> : f.format(a)}</td>
            <td className="num mono">{f.format(b)}{cambio && <i className="marca-cambio" title="Modificado por la limpieza" />}</td>
          </tr>
        );
      })}
    </>
  );
}

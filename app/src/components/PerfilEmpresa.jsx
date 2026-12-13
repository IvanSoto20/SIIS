const Dato = ({ etiqueta, children, ancho }) => (
  <div className={`dato ${ancho ? 'dato--ancho' : ''}`}>
    <dt>{etiqueta}</dt>
    <dd>{children}</dd>
  </div>
);

export default function PerfilEmpresa({ perfil, onPredecir, onVolver, prediciendo, hayResultado }) {
  const [codigo, ...resto] = perfil.ciiu.split(' - ');
  return (
    <div className="paso-contenido">
      <section className="panel" aria-label="Empresa seleccionada">
        <div className="ficha-emp">
          <div className="ficha-emp__id">
            <span className="etiqueta">Paso 2 de 4 · Verifica la empresa</span>
            <h2>{perfil.razon_social}</h2>
            <p className="mono">NIT {perfil.nit}</p>
          </div>
        </div>
        <dl className="datos">
          <Dato etiqueta="CIIU" ancho><span className="mono">{codigo}</span> {resto.join(' - ')}</Dato>
          <Dato etiqueta="Estado 2024">{perfil.estado_actual}</Dato>
          <Dato etiqueta="Punto de entrada">{perfil.punto_entrada}</Dato>
          <Dato etiqueta="Revisor fiscal">{perfil.concepto_revisor_fiscal}</Dato>
          <Dato etiqueta="Reexpresados">{perfil.estados_reexpresados === 'SI' ? 'Sí' : 'No'}</Dato>
          <Dato etiqueta="Distribuyó utilidades">{perfil.distribuyo_utilidades === 'SI' ? 'Sí' : 'No'}</Dato>
        </dl>
        <div className="acciones-paso">
          <button type="button" className="boton boton--sec" onClick={onVolver}>← Cambiar empresa</button>
          <button type="button" className="boton boton--primario boton--grande" onClick={onPredecir} disabled={prediciendo}>
            {hayResultado ? 'Ejecutar de nuevo' : 'Ejecutar modelo'} <span aria-hidden="true">→</span>
          </button>
        </div>
      </section>
    </div>
  );
}

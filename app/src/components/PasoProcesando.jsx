import { useEffect, useState } from 'react';

/** Pantalla del paso 3: las tres primeras etapas avanzan con el tiempo; la última se cierra cuando llega la respuesta. */
export default function PasoProcesando({ empresa, meta, completo }) {
  const [hechos, setHechos] = useState(0);
  useEffect(() => {
    const t = [1, 2, 3].map((n) => setTimeout(() => setHechos((h) => Math.max(h, n)), n * 280));
    return () => t.forEach(clearTimeout);
  }, []);

  const etapas = [
    `Variables 2024 de la empresa (${meta?.n_variables ?? 48})`,
    `Evaluación de ${meta?.n_arboles ?? 550} árboles de decisión`,
    'Contribución de cada variable (SHAP)',
    'Contraste con el resultado real de 2025',
  ];
  const n = completo ? 4 : hechos;

  return (
    <div className="paso-contenido">
      <section className="panel proceso" aria-live="polite">
        <div className="proceso__luces" aria-hidden="true"><i /><i /></div>
        <div>
          <p className="etiqueta">Paso 3 de 4</p>
          <h2>Ejecutando el modelo</h2>
          <p className="proceso__empresa">{empresa.razon_social}</p>
        </div>
        <ul className="proceso__etapas">
          {etapas.map((t, i) => {
            const estado = i < n ? 'hecho' : i === n ? 'activo' : 'espera';
            return (
              <li key={t} className={`etapa etapa--${estado}`}>
                <span className="etapa__marca">
                  {estado === 'hecho' ? (
                    <svg viewBox="0 0 16 16" width="12" height="12" aria-hidden="true"><path d="M3 8.5l3.2 3L13 4.8" fill="none" stroke="currentColor" strokeWidth="2.2" strokeLinecap="round" strokeLinejoin="round" /></svg>
                  ) : estado === 'activo' ? <span className="giro" /> : null}
                </span>
                {t}
              </li>
            );
          })}
        </ul>
        <div className="proceso__barra"><i style={{ width: `${(n / 4) * 100}%` }} /></div>
      </section>
    </div>
  );
}

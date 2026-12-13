import { textoAviso } from '../miempresa/textos.js';

/** Avisos de coherencia de los datos propios (no impiden calcular). */
export default function Advertencias({ avisos }) {
  if (!avisos?.length) return null;
  return (
    <ul className="avisos-datos" aria-label="Advertencias sobre los datos">
      {avisos.map((a) => (
        <li key={a.codigo} className={`aviso ${a.nivel === 'info' ? 'aviso--info' : 'aviso--alerta'}`} role={a.nivel === 'info' ? undefined : 'alert'}>
          {textoAviso(a)}
        </li>
      ))}
    </ul>
  );
}

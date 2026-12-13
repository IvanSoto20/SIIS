import { useEffect, useState } from 'react';

const sinMovimiento = () => window.matchMedia?.('(prefers-reduced-motion: reduce)').matches;

/** Anima un numero de 0 al objetivo (ease-out). Sin animacion si el usuario pide menos movimiento. */
export function useContador(objetivo, ms = 900) {
  const [valor, setValor] = useState(0);
  useEffect(() => {
    if (sinMovimiento()) {
      setValor(objetivo);
      return undefined;
    }
    let raf;
    let t0;
    const paso = (t) => {
      t0 ??= t;
      const k = Math.min((t - t0) / ms, 1);
      setValor(objetivo * (1 - (1 - k) ** 3));
      if (k < 1) raf = requestAnimationFrame(paso);
    };
    raf = requestAnimationFrame(paso);
    return () => cancelAnimationFrame(raf);
  }, [objetivo, ms]);
  return valor;
}

/** Devuelve false en el primer render y true en el siguiente cuadro: permite transiciones CSS de entrada. */
export function useMontado() {
  const [listo, setListo] = useState(false);
  useEffect(() => {
    const id = requestAnimationFrame(() => setListo(true));
    return () => cancelAnimationFrame(id);
  }, []);
  return listo;
}

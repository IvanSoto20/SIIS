import { useCallback, useEffect, useState } from 'react';

// El historial vive en el navegador de cada visitante (localStorage): en Vercel el servidor no tiene
// disco persistente y así los casos de una persona no se mezclan con los de otra.
const CLAVE = 'siis-historial-v1';
const MAXIMO = 50;

function leer() {
  try {
    const datos = JSON.parse(localStorage.getItem(CLAVE));
    return Array.isArray(datos) ? datos.filter((i) => i?.id && i.fecha && i.resultado?.empresa?.nit && i.resultado?.prediccion) : [];
  } catch {
    return [];
  }
}

function escribir(lista) {
  try {
    localStorage.setItem(CLAVE, JSON.stringify(lista));
  } catch {
    /* almacenamiento lleno o bloqueado: el historial sigue en memoria durante la sesión */
  }
}

const nuevoId = () => (globalThis.crypto?.randomUUID?.() ?? `${Date.now()}-${Math.random().toString(16).slice(2)}`);

export default function useHistorial() {
  const [items, setItems] = useState(leer);

  // Mantiene sincronizadas varias pestañas abiertas
  useEffect(() => {
    const alCambiar = (e) => e.key === CLAVE && setItems(leer());
    window.addEventListener('storage', alCambiar);
    return () => window.removeEventListener('storage', alCambiar);
  }, []);

  const agregar = useCallback((resultado) => {
    const item = { id: nuevoId(), fecha: new Date().toISOString(), resultado };
    setItems((prev) => {
      const lista = [item, ...prev].slice(0, MAXIMO);
      escribir(lista);
      return lista;
    });
    return item;
  }, []);

  const eliminar = useCallback((id) => {
    setItems((prev) => {
      const lista = prev.filter((i) => i.id !== id);
      escribir(lista);
      return lista;
    });
  }, []);

  const vaciar = useCallback(() => {
    escribir([]);
    setItems([]);
  }, []);

  return { items, agregar, eliminar, vaciar, maximo: MAXIMO };
}

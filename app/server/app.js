import express from 'express';
import helmet from 'helmet';
import { CAMPOS, REVISORES, SECCIONES } from './pipeline.js';
import { buscar, datos, empresaAlAzar, indicePorNit, perfilEmpresa, predecir, predecirPropia } from './data.js';

const app = express();
app.disable('x-powered-by');
app.use(helmet());
app.use(express.json({ limit: '2kb' }));

const NIT_VALIDO = /^\d{5,12}$/;

app.get('/api/health', (_req, res) => {
  const { n, meta } = datos();
  res.json({ ok: true, empresas: n, corte: meta.corte });
});

// Metadatos del modelo: variables, metricas de validacion cruzada, umbrales y calibracion
app.get('/api/meta', (_req, res) => {
  res.set('Cache-Control', 'public, max-age=300, s-maxage=3600');
  res.json(datos().meta);
});

// Busqueda por NIT (prefijo) o por razon social (todas las palabras)
app.get('/api/empresas', (req, res) => {
  const q = typeof req.query.q === 'string' ? req.query.q.slice(0, 80) : '';
  const limite = Math.min(Math.max(parseInt(req.query.limite, 10) || 20, 1), 50);
  res.json(buscar(q, limite));
});

// Empresa al azar
app.get('/api/ejemplo', (_req, res) => {
  res.set('Cache-Control', 'no-store');
  res.json(empresaAlAzar());
});

app.get('/api/empresas/:nit', (req, res) => {
  const i = NIT_VALIDO.test(req.params.nit) ? indicePorNit(req.params.nit) : undefined;
  if (i === undefined) return res.status(404).json({ error: 'Empresa no encontrada' });
  res.json(perfilEmpresa(i));
});

app.post('/api/predict', (req, res) => {
  const nit = String(req.body?.nit ?? '');
  if (!NIT_VALIDO.test(nit)) return res.status(400).json({ error: 'NIT inválido' });
  const i = indicePorNit(nit);
  if (i === undefined) return res.status(404).json({ error: 'Empresa no encontrada' });
  res.json(predecir(i));
});

// Empresa propia: datos crudos del usuario -> pipeline -> modelo. No se almacena ni se registra el contenido.
app.post('/api/propia/predecir', (req, res) => res.json(predecirPropia(req.body)));

// Catálogo de campos del formulario (el mismo que usa la validación)
app.get('/api/propia/campos', (_req, res) => {
  res.set('Cache-Control', 'public, max-age=300, s-maxage=3600');
  res.json({ secciones: SECCIONES, campos: CAMPOS, revisores: REVISORES });
});

app.use('/api', (_req, res) => res.status(404).json({ error: 'Ruta no encontrada' }));

// eslint-disable-next-line no-unused-vars
app.use((err, _req, res, _next) => {
  const status = err.status && err.status < 500 ? err.status : 500;
  if (status === 500) console.error(err.message); // nunca se registra el cuerpo de la solicitud
  res.status(status).json({
    error: status === 500 ? 'Error interno' : err.publico ? err.message : 'Solicitud inválida',
    ...(err.publico && err.campo ? { campo: err.campo } : {}),
    ...(err.publico && err.faltan ? { faltan: err.faltan } : {}),
  });
});

export default app;

// Servidor local. En desarrollo atiende /api (Vite hace proxy); con `npm run build` previo
// tambien sirve el frontend compilado, util para probar el comportamiento de produccion.
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import express from 'express';
import app from './app.js';
import { datos } from './data.js';

const dist = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..', 'dist');
if (fs.existsSync(dist)) app.use(express.static(dist));

const puerto = Number(process.env.PORT) || 3001;
datos(); // precarga el modelo para que la primera consulta no espere
app.listen(puerto, () => console.log(`API lista en http://localhost:${puerto}`));

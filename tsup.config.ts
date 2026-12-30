// @ts-nocheck
import { defineConfig } from 'tsup';
import { copyFileSync, mkdirSync } from 'node:fs';
import { join } from 'node:path';

export default defineConfig({
  // On compile l'API publique ET le worker comme deux points d'entrée distincts
  entry: {
    index: 'js/index.ts',
    worker: 'js/worker.ts',
  },
  // Le format ESM est requis pour `import.meta.url` et les Web Workers modernes
  format: ['esm'],
  dts: true,
  sourcemap: true,
  clean: true,
  target: 'es2022',
  platform: 'browser',

  // On embarque le wrapper JS de wasm-pack (pkg/*.js) directement dans le bundle du worker
  noExternal: [/\.\.\/pkg\/.*/],

  // On copie le binaire .wasm brut dans dist/ pour qu'il soit résolu à côté de worker.js
  onSuccess: async () => {
    mkdirSync('dist', { recursive: true });
    copyFileSync(
      join('pkg', 'natural_search_filter_wasm_bg.wasm'),
      join('dist', 'natural_search_filter_wasm_bg.wasm')
    );
    console.log('✓ Fichier natural_search_filter_wasm_bg.wasm copié dans dist/');
  },
});

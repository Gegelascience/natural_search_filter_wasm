import init, { GenerativeFacetLlm, SemanticFacetExtractor } from '../pkg/natural_search_filter_wasm.js';
import { SemanticEngine } from './semantic.js';
import { DEFAULT_THRESHOLDS } from './validator.js';

let llmExtractor: GenerativeFacetLlm | null = null;
let semanticExtractor: SemanticFacetExtractor | null = null;
let semanticEngine: SemanticEngine | null = null;
let currentMode: 'semantic' | 'llm' = 'semantic';

export interface DownloadProgress {
  file: 'model' | 'tokenizer' | 'config';
  loaded: number;
  total: number;
  percentage: number;
}

export const DEFAULT_CACHE_NAME = 'facet-llm-v1';



async function fetchWithCacheAndProgress(
  url: string,
  fileType: 'model' | 'tokenizer' | 'config',
  onProgress: (progress: DownloadProgress) => void,
  cacheName = DEFAULT_CACHE_NAME
): Promise<Uint8Array> {
  const cache = await caches.open(cacheName);
  let response = await cache.match(url);

  if (!response) {
    const networkResponse = await fetch(url);
    if (!networkResponse.ok) {
      throw new Error(`Échec du téléchargement (${networkResponse.status}) : ${url}`);
    }
    // On sauvegarde une copie dans le cache sans bloquer la lecture du stream
    await cache.put(url, networkResponse.clone());
    response = networkResponse;
  }

  // Récupération de la taille totale (attention aux en-têtes manquants sur certains CDN)
  const contentLength = response.headers.get('content-length');
  const total = contentLength ? parseInt(contentLength, 10) : 0;

  if (!response.body) {
    const buffer = await response.arrayBuffer();
    onProgress({ file: fileType, loaded: buffer.byteLength, total: buffer.byteLength, percentage: 100 });
    return new Uint8Array(buffer);
  }

  const reader = response.body.getReader();
  const chunks: Uint8Array[] = [];
  let loaded = 0;

  while (true) {
    const { done, value } = await reader.read();
    if (done) break;

    chunks.push(value);
    loaded += value.byteLength;

    const percentage = total > 0 ? Math.min(100, Math.round((loaded / total) * 100)) : 0;
    onProgress({ file: fileType, loaded, total, percentage });
  }

  // Assemblage final en un seul Uint8Array
  const fullBuffer = new Uint8Array(loaded);
  let offset = 0;
  for (const chunk of chunks) {
    fullBuffer.set(chunk, offset);
    offset += chunk.byteLength;
  }

  return fullBuffer;
}



self.onmessage = async (event: MessageEvent) => {
  const { id, type, payload } = event.data;

  try {
    if (type === 'INIT') {
      await init(payload.wasmUrl);
      currentMode = payload.mode;

      if (currentMode === 'semantic') {
        const [weightsBytes, configBytes, tokenizerBytes] = await Promise.all([
          fetchWithCacheAndProgress(payload.modelUrl, 'model', (p) => self.postMessage({ id, type: 'PROGRESS', progress: p })),
          fetchWithCacheAndProgress(payload.configUrl, 'config', (p) => self.postMessage({ id, type: 'PROGRESS', progress: p })),
          fetchWithCacheAndProgress(payload.tokenizerUrl, 'tokenizer', (p) => self.postMessage({ id, type: 'PROGRESS', progress: p })),
        ]);

        const configJson = new TextDecoder().decode(configBytes);
        semanticExtractor = new SemanticFacetExtractor(weightsBytes, configJson, tokenizerBytes);
        semanticEngine = new SemanticEngine(payload.contrastThreshold ?? 0.03, payload.thresholds ?? DEFAULT_THRESHOLDS);
        
        if (payload.facets) {
          semanticEngine.buildIndex(semanticExtractor, payload.facets);
        }
      } else {
        const [ggufBytes, tokenizerBytes] = await Promise.all([
          fetchWithCacheAndProgress(payload.modelUrl, 'model', (p) => self.postMessage({ id, type: 'PROGRESS', progress: p })),
          fetchWithCacheAndProgress(payload.tokenizerUrl, 'tokenizer', (p) => self.postMessage({ id, type: 'PROGRESS', progress: p })),
        ]);
        llmExtractor = new GenerativeFacetLlm(ggufBytes, tokenizerBytes);
      }

      self.postMessage({ id, type: 'READY' });
    } 
    
    else if (type === 'EXTRACT') {
      if (currentMode === 'semantic') {
        if (!semanticExtractor || !semanticEngine) throw new Error('Moteur sémantique non initialisé.');
        const result = semanticEngine.extract(semanticExtractor, payload.query, payload.facets);
        self.postMessage({ id, type: 'RESULT', result });
      } else {
        if (!llmExtractor) throw new Error('Moteur LLM non initialisé.');
        const rawOutput = llmExtractor.extract_facets(payload.systemPrompt, payload.query);
        const jsonMatch = rawOutput.match(/\{[\s\S]*\}/);
        let parsed = {};
        try { parsed = JSON.parse(jsonMatch ? jsonMatch[0] : '{}'); } catch { parsed = {}; }
        self.postMessage({ id, type: 'RESULT', result: parsed });
      }
    }
  } catch (error: any) {
    self.postMessage({ id, type: 'ERROR', error: error.message });
  }
};

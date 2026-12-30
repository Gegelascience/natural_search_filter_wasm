import init, { FacetLlm } from '../pkg/natural_search_filter_wasm.js';

let extractor: FacetLlm | null = null;

async function fetchWithCache(url: string, cacheName = 'facet-llm-v1'): Promise<Uint8Array> {
  const cache = await caches.open(cacheName);
  let response = await cache.match(url);
  
  if (!response) {
    response = await fetch(url);
    if (!response.ok) throw new Error(`Échec du téléchargement : ${url}`);
    await cache.put(url, response.clone());
  }
  
  const buffer = await response.arrayBuffer();
  return new Uint8Array(buffer);
}

self.onmessage = async (event: MessageEvent) => {
  const { id, type, payload } = event.data;

  try {
    if (type === 'INIT') {
      await init(); // Charge le fichier .wasm
      const [ggufBytes, tokenizerBytes] = await Promise.all([
        fetchWithCache(payload.modelUrl),
        fetchWithCache(payload.tokenizerUrl),
      ]);
      extractor = new FacetLlm(ggufBytes, tokenizerBytes);
      self.postMessage({ id, type: 'READY' });
    } 
    
    else if (type === 'EXTRACT') {
      if (!extractor) throw new Error('Le modèle n’est pas encore initialisé.');
      const rawJson = extractor.extract_facets(payload.systemPrompt, payload.query);
      const parsed = JSON.parse(rawJson);
      self.postMessage({ id, type: 'RESULT', result: parsed });
    }
  } catch (error: any) {
    self.postMessage({ id, type: 'ERROR', error: error.message });
  }
};
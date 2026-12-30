import init, { FacetLlm } from '../pkg/natural_search_filter_wasm.js';

let extractor: FacetLlm | null = null;

export interface DownloadProgress {
  file: 'model' | 'tokenizer';
  loaded: number;
  total: number;
  percentage: number;
}

async function fetchWithCacheAndProgress(
  url: string,
  fileType: 'model' | 'tokenizer',
  onProgress: (progress: DownloadProgress) => void,
  cacheName = 'facet-llm-v1'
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
      await init(payload.wasmUrl); // Charge le .wasm

      // Téléchargement séquentiel ou parallèle avec remontée d'événements
      const tokenizerBytes = await fetchWithCacheAndProgress(
        payload.tokenizerUrl,
        'tokenizer',
        (progress) => self.postMessage({ id, type: 'PROGRESS', progress })
      );

      const ggufBytes = await fetchWithCacheAndProgress(
        payload.modelUrl,
        'model',
        (progress) => self.postMessage({ id, type: 'PROGRESS', progress })
      );

      extractor = new FacetLlm(ggufBytes, tokenizerBytes);
      self.postMessage({ id, type: 'READY' });
    } 
    
    else if (type === 'EXTRACT') {
        if (!extractor) throw new Error('Le modèle n’est pas encore initialisé.');
  
        const rawOutput = extractor.extract_facets(payload.systemPrompt, payload.query);
        
        // Sécurité : extraire le premier bloc {...} valide même si du texte traîne
        const jsonMatch = rawOutput.match(/\{[\s\S]*\}/);
        const jsonString = jsonMatch ? jsonMatch[0] : '{}';
        
        let parsed = {};
        try {
            parsed = JSON.parse(jsonString);
        } catch {
            // En cas de JSON tronqué (ex: limite de 128 tokens atteinte), on échoue silencieusement
            parsed = {};
        }
        self.postMessage({ id, type: 'RESULT', result: parsed });
    }
  } catch (error: any) {
    self.postMessage({ id, type: 'ERROR', error: error.message });
  }
};

import { buildFacetSystemPrompt } from './prompt.js';
import { DEFAULT_THRESHOLDS, sanitizeExtractedFacets, SemanticThresholds, type FacetSchema } from './validator.js';
import { type DownloadProgress, DEFAULT_CACHE_NAME } from './worker.js';

export type { DownloadProgress, FacetSchema };

export type ExtractorMode = 'semantic' | 'llm';

export interface BaseExtractorConfig {
  /** Définition structurée des facettes (recommandé pour la validation et le mode sémantique) */
  facets?: Record<string, FacetSchema>;
  /** URL personnalisée vers le fichier .wasm si hébergé sur un CDN externe */
  wasmUrl?: string;
}

export interface SemanticExtractorConfig extends BaseExtractorConfig {
  mode: 'semantic';
  /** Le schéma des facettes est obligatoire en mode sémantique pour pré-calculer les embeddings */
  facets: Record<string, FacetSchema>;
  /** Seuil de similarité cosinus entre 0 et 1 (défaut : 0.03) */
  contrastThreshold?: number;
  /** Seuils de filtrage pour les facettes simples et multiples (défaut : { single: { minScore: 0.35, contrast: 0.05 }, multi: { minScore: 0.45, marginFromTop: 0.08, maxItems: 3 } }) */
  thresholds?: Partial<SemanticThresholds>;
}

export interface LlmExtractorConfig extends BaseExtractorConfig {
  mode: 'llm';
  /** Prompt système personnalisé complet (remplace celui généré automatiquement depuis `facets`) */
  systemPrompt?: string;
}

export type ExtractorConfig = SemanticExtractorConfig | LlmExtractorConfig;

export type ConfigForMode<M extends ExtractorMode> = M extends 'semantic'
  ? SemanticExtractorConfig
  : LlmExtractorConfig;

export interface BaseInitOptions {
  modelUrl: string;
  tokenizerUrl: string;
  onProgress?: (progress: DownloadProgress) => void;
}

export interface SemanticInitOptions extends BaseInitOptions {
  /** URL vers le fichier config.json du modèle BERT (obligatoire en mode 'semantic') */
  configUrl: string;
}

export interface LlmInitOptions extends BaseInitOptions {}

export type InitOptionsForMode<M extends ExtractorMode> = M extends 'semantic'
  ? SemanticInitOptions
  : LlmInitOptions;

interface PendingTask {
  resolve: (value: any) => void;
  reject: (reason?: any) => void;
  onProgress?: (progress: DownloadProgress) => void;
}

export class NaturalFacetExtractor<M extends ExtractorMode = ExtractorMode> {
  private worker: Worker;
  private config: ExtractorConfig;
  private systemPrompt: string;
  private pending = new Map<string, PendingTask>();

  constructor(config: ConfigForMode<M>) {
    const resolvedConfig: ExtractorConfig = config;
    this.config = resolvedConfig;

    if (resolvedConfig.mode === 'llm') {
      this.systemPrompt =
        resolvedConfig.systemPrompt ??
        (resolvedConfig.facets ? buildFacetSystemPrompt(resolvedConfig.facets) : '');
    } else {
      this.systemPrompt = '';
    }

    this.worker = new Worker(new URL('./worker.js', import.meta.url), {
      type: 'module',
    });

    this.worker.onmessage = (e: MessageEvent) => {
      const { id, type, result, error, progress } = e.data;
      const task = this.pending.get(id);
      if (!task) return;

      if (type === 'PROGRESS') {
        task.onProgress?.(progress);
        return;
      }

      this.pending.delete(id);
      if (type === 'ERROR') {
        task.reject(new Error(error));
      } else {
        task.resolve(result);
      }
    };
  }

  private send<T>(
    type: string,
    payload: any,
    onProgress?: (progress: DownloadProgress) => void
  ): Promise<T> {
    const id = crypto.randomUUID();
    return new Promise<T>((resolve, reject) => {
      this.pending.set(id, { resolve, reject, onProgress });
      this.worker.postMessage({ id, type, payload });
    });
  }

  async init(options: InitOptionsForMode<M>): Promise<void> {
    const payload: Record<string, any> = {
      mode: this.config.mode,
      modelUrl: options.modelUrl,
      tokenizerUrl: options.tokenizerUrl,
      wasmUrl: this.config.wasmUrl,
      facets: this.config.facets,
    };

    if (this.config.mode === 'semantic') {
      payload.configUrl = (options as SemanticInitOptions).configUrl;
      payload.contrastThreshold = this.config.contrastThreshold ?? 0.03;
      payload.thresholds = this.config.thresholds ?? DEFAULT_THRESHOLDS;
    }

    await this.send<void>('INIT', payload, options.onProgress);
  }

  async extract<T extends Record<string, any> = Record<string, any>>(
    query: string
  ): Promise<T> {
    const rawResult = await this.send<Record<string, any>>('EXTRACT', {
      systemPrompt: this.systemPrompt,
      facets: this.config.facets,
      query,
    });

    return sanitizeExtractedFacets<T>(rawResult, this.config.facets);
  }

  /**
   * Supprime les fichiers modèles mis en cache dans le navigateur (Cache Storage API).
   */
  static async clearCache(cacheName = DEFAULT_CACHE_NAME): Promise<boolean> {
    if (typeof caches === 'undefined') return false;
    return caches.delete(cacheName);
  }

  /**
   * Supprime les fichiers modèles mis en cache dans le navigateur pour cette instance.
   */
  async clearCache(cacheName = DEFAULT_CACHE_NAME): Promise<boolean> {
    return NaturalFacetExtractor.clearCache(cacheName);
  }

  destroy() {
    this.worker.terminate();
    this.pending.clear();
  }
}

import type { DownloadProgress } from './worker.js';
import { buildFacetSystemPrompt, type FacetDefinition } from './prompt.js';
import { sanitizeExtractedFacets, type FacetSchema } from './validator.js';

export type { DownloadProgress };

export interface ExtractorConfig {
  /** Définissez vos facettes structurées (recommandé) */
  facets?: Record<string, FacetSchema>;
  /** Ou passez un prompt système personnalisé complet */
  systemPrompt?: string;
  wasmUrl?: string;
}


export interface InitOptions {
  modelUrl: string;
  tokenizerUrl: string;
  onProgress?: (progress: DownloadProgress) => void;
}

interface PendingTask {
  resolve: (value: any) => void;
  reject: (reason?: any) => void;
  onProgress?: (progress: DownloadProgress) => void;
}

export class NaturalFacetExtractor {
  private worker: Worker;
  private systemPrompt: string;
  private wasmUrl?: string;
  private pending = new Map<string, PendingTask>();
  private facetsSchema?: Record<string, FacetSchema>;

  constructor(config: ExtractorConfig) {
    this.systemPrompt = config.systemPrompt 
  ?? (config.facets ? buildFacetSystemPrompt(config.facets) : '');
    this.wasmUrl = config.wasmUrl;
    this.facetsSchema = config.facets;

    this.worker = new Worker(new URL('./worker.js', import.meta.url), {
      type: 'module',
    });

    this.worker.onmessage = (e: MessageEvent) => {
      const { id, type, result, error, progress } = e.data;
      const task = this.pending.get(id);
      if (!task) return;

      // Événement intermédiaire : on notifie sans fermer la Promise
      if (type === 'PROGRESS') {
        task.onProgress?.(progress);
        return;
      }

      // Événement final : on nettoie et on résout/rejette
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

  async init(options: InitOptions): Promise<void> {
    await this.send<void>(
      'INIT',
      {
        modelUrl: options.modelUrl,
        tokenizerUrl: options.tokenizerUrl,
        wasmUrl: this.wasmUrl,
      },
      options.onProgress
    );
  }

  async extract<T extends Record<string, any> = Record<string, any>>(query: string): Promise<T> {
    const rawResult = await this.send<Record<string, any>>('EXTRACT', {
      systemPrompt: this.systemPrompt,
      query,
    });

    return sanitizeExtractedFacets<T>(rawResult, this.facetsSchema);
  }

  destroy() {
    this.worker.terminate();
    this.pending.clear();
  }
}

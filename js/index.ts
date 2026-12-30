export interface ExtractorConfig {
  modelUrl: string;
  tokenizerUrl: string;
  systemPrompt: string;
}

export class NaturalFacetExtractor {
  private worker: Worker;
  private systemPrompt: string;
  private pending = new Map<string, { resolve: Function; reject: Function }>();

  constructor(config: ExtractorConfig) {
    this.systemPrompt = config.systemPrompt;
    // Syntaxe standard supportée nativement par Vite, Webpack 5 et Parcel
    this.worker = new Worker(new URL('./worker.ts', import.meta.url), {
      type: 'module',
    });

    this.worker.onmessage = (e) => {
      const { id, type, result, error } = e.data;
      const promise = this.pending.get(id);
      if (!promise) return;

      this.pending.delete(id);
      if (type === 'ERROR') promise.reject(new Error(error));
      else promise.resolve(result);
    };
  }

  private send(type: string, payload: any): Promise<any> {
    const id = crypto.randomUUID();
    return new Promise((resolve, reject) => {
      this.pending.set(id, { resolve, reject });
      this.worker.postMessage({ id, type, payload });
    });
  }

  async init(modelUrl: string, tokenizerUrl: string): Promise<void> {
    await this.send('INIT', { modelUrl, tokenizerUrl });
  }

  async extract<T = Record<string, any>>(query: string): Promise<T> {
    return this.send('EXTRACT', {
      systemPrompt: this.systemPrompt,
      query,
    });
  }

  destroy() {
    this.worker.terminate();
  }
}
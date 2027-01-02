# @gegelascience/natural-facet-search

Client-side natural language facet extraction running **100% in the browser** inside a Web Worker, powered by **Rust, Hugging Face Candle, and WebAssembly**.

Extract structured search filters (categories, colors, brands, numeric price ranges) from free-text queries in English and French without sending user queries to a backend server.

## Features

- **Zero Backend Required:** Runs locally in a dedicated Web Worker (non-blocking UI) with automatic browser caching via the `Cache` API.
- **Dual Inference Engine:**
  - `mode: 'semantic'` (**< 50 ms**): Multilingual XLM-RoBERTa / MiniLM bi-encoder paired with a deterministic numeric range extractor (`<`, `>`, `under`, `moins de`, etc.).
  - `mode: 'llm'`: Quantized GGUF generative micro-LLM (`Qwen2.5`) for complex free-form prompt extraction.
- **Multi-Value Facets (`acceptMultiple`):** Extract single values or arrays of normalized values (e.g., multiple categories or colors) with dedicated semantic thresholds and relative margin filtering.
- **Strict Output Validation:** Automatically strips hallucinated keys, enforces TypeScript types (`string`, `number`, `boolean`, and arrays when `acceptMultiple: true`), and normalizes matches against `allowedValues` and `synonyms`.
- **Cross-Lingual Support:** Query in English against French facet values (and vice versa) when using a multilingual embedding model.

## Installation

```bash
npm install @gegelascience/natural-facet-search
```

## Bundler Configuration

### Vite

If you are using **Vite**, exclude this package from dependency pre-bundling so Vite preserves the relative resolution of the Web Worker and `.wasm` binary:

```typescript
// vite.config.ts
import { defineConfig } from 'vite';

export default defineConfig({
  optimizeDeps: {
    exclude: ['@gegelascience/natural-facet-search'],
  },
});
```

### Next.js (App Router / Next 16)

Because `NaturalFacetExtractor` instantiates a Web Worker and relies on the browser `Cache` API, it must only run on the client:

1. Add the package to `transpilePackages` in `next.config.ts`:

```typescript
// next.config.ts
import type { NextConfig } from 'next';

const nextConfig: NextConfig = {
  transpilePackages: ['@gegelascience/natural-facet-search'],
};

export default nextConfig;
```

2. Wrap usage in a Client Component (`"use client"`) and clean up the worker on unmount via `extractor.destroy()`:

```tsx
// components/FacetSearch.tsx
'use client';

import { useEffect, useRef, useState } from 'react';
import { NaturalFacetExtractor } from '@gegelascience/natural-facet-search';

export function FacetSearch() {
  const extractorRef = useRef<NaturalFacetExtractor null |>(null);
  const [ready, setReady] = useState(false);

  useEffect(() => {
    let cancelled = false;
    const extractor = new NaturalFacetExtractor({
      mode: 'semantic',
      facets: {
        category: {
          description: 'Product category',
          allowedValues: ['Shoes', 'Jacket', 'T-shirt', 'Pants'],
          acceptMultiple: true,
        },
      },
    });
    extractorRef.current = extractor;

    extractor
      .init({
        modelUrl: 'https://huggingface.co',
        configUrl: 'https://huggingface.co',
        tokenizerUrl: 'https://huggingface.co',
      })
      .then(() => {
        if (!cancelled) setReady(true);
      });

    return () => {
      cancelled = true;
      extractor.destroy();
      extractorRef.current = null;
    };
  }, []);

  return <div>{ready ? 'Ready' : 'Loading...'}</div>;
}
```

3. Mount it with `ssr: false` from a Server Component if SSR throws on `window` / `document` / `Worker`:

```tsx
// app/search/page.tsx
import dynamic from 'next/dynamic';

const FacetSearch = dynamic(
  () => import('@/components/FacetSearch').then((m) => m.FacetSearch),
  { ssr: false }
);

export default function SearchPage() {
  return <FacetSearch/>;
}
```

## Quick Start (Semantic Mode — Recommended)

Semantic mode uses a lightweight multilingual encoder (such as `paraphrase-multilingual-MiniLM-L12-v2`) to extract filters in a few milliseconds:

```typescript
import { NaturalFacetExtractor } from '@gegelascience/natural-facet-search';

const extractor = new NaturalFacetExtractor({
  mode: 'semantic',
  contrastThreshold: 0.10, // Optional: minimum score gap above other facet values (default: 0.10)
  facets: {
    category: {
      description: 'Product category',
      allowedValues: ['Shoes', 'Jacket', 'T-shirt', 'Pants'],
      acceptMultiple: true,
      synonyms: {
        Jacket: ['veste', 'coat', 'blouson'],
        Shoes: ['chaussures', 'sneakers'],
      },
    },
    color: {
      description: 'Main color',
      allowedValues: ['Black', 'White', 'Red', 'Blue', 'Green'],
    },
    price_max: {
      type: 'number',
      description: 'Maximum budget',
    },
  },
});

// 1. Download and cache model weights in the browser
await extractor.init({
  modelUrl: 'https://huggingface.co',
  configUrl: 'https://huggingface.co',
  tokenizerUrl: 'https://huggingface.co',
  onProgress: ({ file, percentage }) => {
    console.log(`Loading ${file}: ${percentage}%`);
  },
});

// 2. Extract structured facets from natural language
const filters = await extractor.extract('red jacket or pants under 80 dollars');
// -> { category: ['Jacket', 'Pants'], color: 'Red', price_max: 80 }
```

## Generative Mode (GGUF LLM)

For complex phrasing that goes beyond predefined `allowedValues`, switch to `mode: 'llm'` with a quantized Qwen2.5 GGUF model:

```typescript
import { NaturalFacetExtractor } from '@gegelascience/natural-facet-search';

const llmExtractor = new NaturalFacetExtractor({
  mode: 'llm',
  facets: {
    category: {
      description: 'Product category',
      allowedValues: ['Shoes', 'Jacket', 'T-shirt'],
      acceptMultiple: true,
    },
    price_max: { type: 'number', description: 'Maximum price' },
  },
});

await llmExtractor.init({
  modelUrl: 'https://huggingface.co',
  tokenizerUrl: 'https://huggingface.co',
});

const filters = await llmExtractor.extract('looking for a jacket under 90 bucks');
```

## API Reference

### `new NaturalFacetExtractor(config)`
- `mode`: `'semantic' | 'llm'`
- `facets`: Record of `FacetSchema` definitions (`description`, `type`, `allowedValues`, `synonyms`, `acceptMultiple`).
- `wasmUrl` *(optional)*: Custom URL if hosting the `.wasm` binary on an external CDN.
- `contrastThreshold` *(optional, semantic mode)*: Contrast threshold between the top match and other candidates (default: `0.10`).
- `thresholds` *(optional, semantic mode)*: Separate thresholds for single-value (minScore, contrast) and multi-value (minScore, marginFromTop, maxItems) facets.
- `systemPrompt` *(optional, llm mode)*: Custom system prompt overriding the auto-generated one.
#### FacetSchema
- `description`: Human-readable description of the facet.
- `type` *(optional)*: `'string' | 'number' | 'boolean'` (default: `'string'`).
- `allowedValues` *(optional)*: Allowed values for strict normalization.
- `synonyms` *(optional)*: Map of canonical values to alias/translation lists.
- `acceptMultiple` *(optional)*: When true, returns a deduplicated array of matching values instead of a single value.

### `extractor.init(options)`
Downloads (or loads from browser Cache Storage) the model files and initializes the WASM engine inside the Web Worker.

### `extractor.extract<T>(query: string): Promise<T>`
Extracts, validates, and returns a typed JSON object matching your `facets` schema.

### `extractor.clearCache()` / `NaturalFacetExtractor.clearCache()`
Deletes cached model weights from the browser's `CacheStorage` (useful when upgrading model URLs or freeing disk space).

### `extractor.destroy()`
Terminates the underlying Web Worker and frees WASM linear memory.

## Hosting Model Weights & CORS

- Model files (`.safetensors`, `.gguf`, `tokenizer.json`) are **not** bundled inside the npm package.
- If you self-host model files on S3, Cloudflare R2, or Nginx, ensure your server exposes the `Content-Length` header (`Access-Control-Expose-Headers: Content-Length`) so `onProgress` can compute accurate percentages.

## License

MIT
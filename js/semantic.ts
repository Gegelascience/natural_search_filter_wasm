import type { SemanticFacetExtractor } from '../pkg/natural_search_filter_wasm.js';
import type { FacetSchema } from './validator.js';

interface PrecomputedFacet {
  key: string;
  value: string | number;
  vector: Float32Array;
}

export class SemanticEngine {
  private index: PrecomputedFacet[] = [];
  private threshold: number;

  constructor(threshold = 0.55) {
    this.threshold = threshold;
  }

  /** Pré-calcule une seule fois les vecteurs des valeurs autorisées */
  buildIndex(extractor: SemanticFacetExtractor, facets: Record<string, FacetSchema>) {
    this.index = [];
    for (const [key, def] of Object.entries(facets)) {
      if (!def.allowedValues?.length) continue;

      for (const val of def.allowedValues) {
        // On vectorise la valeur pure ("Veste", "Rouge") pour qu'elle corresponde 
        // directement aux mots de la requête utilisateur ("veste", "rouge")
        const vec = extractor.embed(String(val));
        this.index.push({ key, value: val, vector: vec });
      }
    }
  }

  extract(
    extractor: SemanticFacetExtractor,
    query: string,
    facets: Record<string, FacetSchema>
  ): Record<string, any> {
    const result: Record<string, any> = {};

    // 1. Extraction déterministe des contraintes numériques (ex: prix_max, prix_min)
    this.extractNumbers(query, facets, result);

    // 2. Découpage en n-grammes (mots simples et groupes de 2 mots)
    const words = query
      .toLowerCase()
      .replace(/[^\p{L}\p{N}\s-]/gu, ' ')
      .split(/\s+/)
      .filter((w) => w.length > 2);

    const ngrams = [...words];
    for (let i = 0; i < words.length - 1; i++) {
      ngrams.push(`${words[i]} ${words[i + 1]}`);
    }

    // 3. Matching sémantique par similarité cosinus
    const bestScores: Record<string, number> = {};

    for (const gram of ngrams) {
      const normalizedGram = this.normalize(gram);

      for (const item of this.index) {
        const normalizedVal = this.normalize(String(item.value));
        // Correspondance exacte ou au pluriel/féminin simple ("rouge"/"rouges", "noir"/"noire")
        if (
          normalizedGram === normalizedVal ||
          normalizedGram === `${normalizedVal}s` ||
          normalizedGram === `${normalizedVal}e` ||
          normalizedGram === `${normalizedVal}es`
        ) {
          bestScores[item.key] = 1.0;
          result[item.key] = item.value;
        }
      }
    }

    // 2. Fallback sémantique BERT (uniquement pour les facettes non encore trouvées, ex: synonymes "blouson" -> "Veste", "écarlate" -> "Rouge")
    for (const gram of ngrams) {
      // On privilégie les mots simples (unigrammes) ou bi-grammes uniquement si la facette n'est pas encore résolue à 1.0
      const gramVec = extractor.embed(gram);

      for (const item of this.index) {
        if (bestScores[item.key] === 1.0) continue; // Ne jamais écraser un match exact !

        const score = dotProduct(gramVec, item.vector);
        if (score >= this.threshold && score > (bestScores[item.key] ?? 0)) {
          bestScores[item.key] = score;
          result[item.key] = item.value;
        }
      }
    }

    return result;
  }

  private extractNumbers(
    query: string,
    facets: Record<string, FacetSchema>,
    result: Record<string, any>
  ) {
    const lower = query.toLowerCase();

    // Détection de plafond ("moins de 80", "< 80", "max 80", "budget 80")
    const maxMatch = lower.match(/(?:moins de|<|<=|max(?:imum)?|budget|jusqu'?a)\s*(\d+(?:[.,]\d+)?)/);
    if (maxMatch) {
      const val = parseFloat(maxMatch[1].replace(',', '.'));
      const maxKey = Object.keys(facets).find((k) => facets[k].type === 'number' && k.includes('max'));
      if (maxKey) result[maxKey] = val;
    }

    // Détection de plancher ("plus de 20", "> 20", "min 20", "a partir de 20")
    const minMatch = lower.match(/(?:plus de|>|>=|min(?:imum)?|a partir de)\s*(\d+(?:[.,]\d+)?)/);
    if (minMatch) {
      const val = parseFloat(minMatch[1].replace(',', '.'));
      const minKey = Object.keys(facets).find((k) => facets[k].type === 'number' && k.includes('min'));
      if (minKey) result[minKey] = val;
    }
  }

  private normalize(str: string): string {
    return str
      .toLowerCase()
      .normalize('NFD')
      .replace(/[\u0300-\u036f]/g, '')
      .trim();
  }
}

function dotProduct(a: Float32Array, b: Float32Array): number {
  let sum = 0;
  for (let i = 0; i < a.length; i++) sum += a[i] * b[i];
  return sum;
}



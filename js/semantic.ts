import type { SemanticFacetExtractor } from '../pkg/natural_search_filter_wasm.js';
import type { FacetSchema } from './validator.js';

interface PrecomputedFacet {
  key: string;
  /** Valeur officielle retournée dans le JSON final (ex: "Veste") */
  value: string | number;
  /** Terme utilisé pour la recherche lexicale et vectorielle (ex: "Veste" ou "jacket") */
  searchTerm: string;
  vector: Float32Array;
}

export class SemanticEngine {
  private index: PrecomputedFacet[] = [];
  private contrastThreshold: number;

  /**
   * @param contrastThreshold Écart minimum entre la meilleure valeur d'une facette 
   * et la moyenne des autres valeurs de cette même facette (défaut : 0.05)
   */
  constructor(contrastThreshold = 0.03) {
    this.contrastThreshold = contrastThreshold;
  }

  buildIndex(extractor: SemanticFacetExtractor, facets: Record<string, FacetSchema>) {
    this.index = [];

    for (const [key, def] of Object.entries(facets)) {
      if (!def.allowedValues?.length) continue;

      for (const officialValue of def.allowedValues) {
        // 1. Indexer la valeur officielle (ex: "Veste")
        const officialTerm = String(officialValue);
        this.index.push({
          key,
          value: officialValue,
          searchTerm: officialTerm,
          vector: extractor.embed(officialTerm.toLowerCase()),
        });

        // 2. Indexer ses synonymes / traductions éventuels (ex: ["jacket", "blouson"])
        const aliases = def.synonyms?.[officialTerm] ?? [];
        for (const alias of aliases) {
          this.index.push({
            key,
            value: officialValue, // Pointe toujours vers la valeur officielle "Veste" !
            searchTerm: alias,
            vector: extractor.embed(alias.toLowerCase()),
          });
        }
      }
    }
  }

  extract(
    extractor: SemanticFacetExtractor,
    query: string,
    facets: Record<string, FacetSchema>
  ): Record<string, any> {
    const result: Record<string, any> = {};
    console.log('[Semantic] 1. Query reçue :', query, '| Index size :', this.index.length);
    // 1. Extraction numérique ET suppression de l'expression de prix de la requête
    let remainingQuery = this.extractAndStripNumbers(query, facets, result);
    console.log('[Semantic] 2. Après stripNumbers :', remainingQuery, '| result :', result);
    // 2. Correspondance lexicale directe sur le texte restant
    const normalizedQuery = ` ${this.normalize(remainingQuery)} `;
    const resolvedKeys = new Set<string>();

    for (const item of this.index) {
      const normTerm = this.normalize(item.searchTerm);
      const regex = new RegExp(`(?:^|\\s)${escapeRegex(normTerm)}(?:s|e|es)?(?:\\s|$)`);
      if (regex.test(normalizedQuery)) {
        result[item.key] = item.value;
        resolvedKeys.add(item.key);
        // On retire le mot trouvé pour ne pas polluer BERT
        remainingQuery = remainingQuery.replace(new RegExp(escapeRegex(normTerm), 'gi'), ' ');
      }
    }

    const categoricalKeys = Object.keys(facets).filter((k) => facets[k].allowedValues?.length);
    if (categoricalKeys.every((k) => resolvedKeys.has(k))) {
      return result;
    }

    // 3. Découpage du texte résiduel (ex: "red jacket" -> ["red", "jacket"])
    const residualWords = this.normalize(remainingQuery)
      .split(/\s+/)
      .filter((w) => w.length > 1);

        // 4. Évaluation globale : chaque mot vote pour la facette où il a le meilleur score
    const bestMatchPerKey: Record<string, { value: string | number; score: number; diff: number }> = {};

    for (const word of residualWords) {
      const wordVec = extractor.embed(word.toLowerCase());

      for (const key of categoricalKeys) {
        if (resolvedKeys.has(key)) continue;

        const candidates = this.index.filter((item) => item.key === key);
        const scored = candidates
          .map((c) => ({ value: c.value, score: dotProduct(wordVec, c.vector) }))
          .sort((a, b) => b.score - a.score);

        const best = scored[0];
        const meanOthers =
          scored.length > 1
            ? scored.slice(1).reduce((acc, s) => acc + s.score, 0) / (scored.length - 1)
            : 0;
        const diff = best.score - meanOthers;

        // On garde le meilleur candidat pour cette facette parmi tous les mots de la phrase
        if (diff >= this.contrastThreshold && best.score > 0.35) {
          if (!bestMatchPerKey[key] || best.score > bestMatchPerKey[key].score) {
            bestMatchPerKey[key] = { value: best.value, score: best.score, diff };
          }
        }
      }
    }

    for (const [key, match] of Object.entries(bestMatchPerKey)) {
      result[key] = match.value;
    }


    return result;
  }

  private extractNumbers(
    query: string,
    facets: Record<string, FacetSchema>,
    result: Record<string, any>
  ) {
    const lower = query.toLowerCase();

    const maxMatch = lower.match(
      /(?:moins de|jusqu'?[àa]|under|less than|below|<|<=|max(?:imum)?|budget)\s*[$€£]?\s*(\d+(?:[.,]\d+)?)/
    );
    if (maxMatch) {
      const val = parseFloat(maxMatch[1].replace(',', '.'));
      const maxKey = Object.keys(facets).find((k) => facets[k].type === 'number' && k.includes('max'));
      if (maxKey) result[maxKey] = val;
    }

    const minMatch = lower.match(
      /(?:plus de|[àa] partir de|over|more than|above|>|>=|min(?:imum)?)\s*[$€£]?\s*(\d+(?:[.,]\d+)?)/
    );
    if (minMatch) {
      const val = parseFloat(minMatch[1].replace(',', '.'));
      const minKey = Object.keys(facets).find((k) => facets[k].type === 'number' && k.includes('min'));
      if (minKey) result[minKey] = val;
    }
  }

  private extractAndStripNumbers(
    query: string,
    facets: Record<string, FacetSchema>,
    result: Record<string, any>
  ): string {
    let cleaned = query;

    const maxRegex =
      /(?:moins de|jusqu'?[àa]|under|less than|below|<|<=|max(?:imum)?|budget)\s*[$€£]?\s*(\d+(?:[.,]\d+)?)\s*(?:euros?|dollars?|usd|eur|[$€£])?/gi;
    const maxMatch = maxRegex.exec(cleaned);
    if (maxMatch) {
      const val = parseFloat(maxMatch[1].replace(',', '.'));
      const maxKey = Object.keys(facets).find((k) => facets[k].type === 'number' && k.includes('max'));
      if (maxKey) result[maxKey] = val;
      cleaned = cleaned.replace(maxMatch[0], ' ');
    }

    const minRegex =
      /(?:plus de|[àa] partir de|over|more than|above|>|>=|min(?:imum)?)\s*[$€£]?\s*(\d+(?:[.,]\d+)?)\s*(?:euros?|dollars?|usd|eur|[$€£])?/gi;
    const minMatch = minRegex.exec(cleaned);
    if (minMatch) {
      const val = parseFloat(minMatch[1].replace(',', '.'));
      const minKey = Object.keys(facets).find((k) => facets[k].type === 'number' && k.includes('min'));
      if (minKey) result[minKey] = val;
      cleaned = cleaned.replace(minMatch[0], ' ');
    }

    return cleaned;
  }

  private normalize(str: string): string {
    return str
      .toLowerCase()
      .normalize('NFD')
      .replace(/[\u0300-\u036f]/g, '')
      .replace(/[^\p{L}\p{N}\s-]/gu, ' ')
      .replace(/\s+/g, ' ')
      .trim();
  }
}

function escapeRegex(str: string): string {
  return str.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
}

function dotProduct(a: Float32Array, b: Float32Array): number {
  let sum = 0;
  for (let i = 0; i < a.length; i++) sum += a[i] * b[i];
  return sum;
}

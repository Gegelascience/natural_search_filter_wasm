import type { SemanticFacetExtractor } from '../pkg/natural_search_filter_wasm.js';
import type { FacetSchema, SemanticThresholds, } from './validator.js';
import { DEFAULT_THRESHOLDS } from './validator.js';

interface PrecomputedFacet {
  key: string;
  /** Valeur officielle retournée dans le JSON final (ex: "Veste") */
  value: string | number;
  /** Terme utilisé pour la recherche lexicale et vectorielle (ex: "Veste" ou "jacket") */
  searchTerm: string;
  vector: Float32Array;
  acceptMultiple?: boolean;
}

export class SemanticEngine {
  private index: PrecomputedFacet[] = [];
  private thresholds: SemanticThresholds;

  /**
   * @param contrastThreshold Écart minimum entre la meilleure valeur d'une facette 
   * et la moyenne des autres valeurs de cette même facette (défaut : 0.05)
   */
  constructor(contrastThreshold = 0.03,thresholds?: Partial<SemanticThresholds>) {
    this.thresholds = {
      single: {
        minScore: thresholds?.single?.minScore ?? DEFAULT_THRESHOLDS.single.minScore,
        contrast: thresholds?.single?.contrast ?? contrastThreshold,
      },
      multi: {
        minScore: thresholds?.multi?.minScore ?? DEFAULT_THRESHOLDS.multi.minScore,
        marginFromTop: thresholds?.multi?.marginFromTop ?? DEFAULT_THRESHOLDS.multi.marginFromTop,
        maxItems: thresholds?.multi?.maxItems ?? DEFAULT_THRESHOLDS.multi.maxItems,
      },
    };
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
          acceptMultiple: def.acceptMultiple,
        });

        // 2. Indexer ses synonymes / traductions éventuels (ex: ["jacket", "blouson"])
        const aliases = def.synonyms?.[officialTerm] ?? [];
        for (const alias of aliases) {
          this.index.push({
            key,
            value: officialValue, // Pointe toujours vers la valeur officielle "Veste" !
            searchTerm: alias,
            vector: extractor.embed(alias.toLowerCase()),
            acceptMultiple: def.acceptMultiple,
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
    // 1. Extraction numérique ET suppression de l'expression de prix de la requête
    let remainingQuery = this.extractAndStripNumbers(query, facets, result);

    // 2. Correspondance lexicale directe sur le texte restant
    const normalizedQuery = ` ${this.normalize(remainingQuery)} `;
    const resolvedKeys = new Set<string>();
    const multiScores: Record<string, Map<string | number, number>> = {};

    for (const item of this.index) {
      const acceptMultiple = Boolean(facets[item.key]?.acceptMultiple);
      const normTerm = this.normalize(item.searchTerm);
      const regex = new RegExp(`(?:^|\\s)${escapeRegex(normTerm)}(?:s|e|es)?(?:\\s|$)`);

      if (regex.test(normalizedQuery)) {
        if (acceptMultiple) {
          multiScores[item.key] ??= new Map();
          // Bonus élevé pour un match lexical explicite afin qu'il survive au filtrage par marge
          multiScores[item.key].set(item.value, Math.max(multiScores[item.key].get(item.value) ?? 0, 1.0));
        } else if (!resolvedKeys.has(item.key)) {
          result[item.key] = item.value;
          resolvedKeys.add(item.key);
        }
        // On retire le mot trouvé pour ne pas polluer BERT
        remainingQuery = remainingQuery.replace(new RegExp(escapeRegex(normTerm), 'gi'), ' ');
      }
    }

    const categoricalKeys = Object.keys(facets).filter((k) => facets[k].allowedValues?.length);
    const hasAnyMultiFacet = categoricalKeys.some((k) => Boolean(facets[k].acceptMultiple));
    if (!hasAnyMultiFacet && categoricalKeys.every((k) => resolvedKeys.has(k))) {
      return result;
    }

    // 3. Découpage du texte résiduel (ex: "red jacket" -> ["red", "jacket"])
    const residualWords = this.normalize(remainingQuery)
      .split(/\s+/)
      .filter((w) => w.length > 1);

    // 4. Évaluation globale
    const bestSingleMatch: Record<string, { value: string | number; score: number }> = {};

    for (const word of residualWords) {
      const wordVec = extractor.embed(word.toLowerCase());

      for (const key of categoricalKeys) {
        const acceptMultiple = Boolean(facets[key]?.acceptMultiple);
        if (!acceptMultiple && resolvedKeys.has(key)) continue;

        const candidates = this.index.filter((item) => item.key === key);
        if (!candidates.length) continue;

        const scored = candidates
          .map((c) => ({ value: c.value, score: dotProduct(wordVec, c.vector) }))
          .sort((a, b) => b.score - a.score);

        const best = scored[0];

        if (acceptMultiple) {
          if (best.score >= this.thresholds.multi.minScore) {
            multiScores[key] ??= new Map();
            multiScores[key].set(
              best.value,
              Math.max(multiScores[key].get(best.value) ?? 0, best.score)
            );
          }
        } else {
          const meanOthers =
            scored.length > 1
              ? scored.slice(1).reduce((acc, s) => acc + s.score, 0) / (scored.length - 1)
              : 0;
          const diff = best.score - meanOthers;

          if (diff >= this.thresholds.single.contrast && best.score >= this.thresholds.single.minScore) {
            if (!bestSingleMatch[key] || best.score > bestSingleMatch[key].score) {
              bestSingleMatch[key] = { value: best.value, score: best.score };
            }
          }
        }
      }
    }

    for (const [key, match] of Object.entries(bestSingleMatch)) {
      result[key] = match.value;
    }

    // 5. Filtrage multi-valeurs : seuil absolu + marge relative au meilleur score de la facette
    const { minScore: multiMinScore, marginFromTop, maxItems } = this.thresholds.multi;
    

    for (const key of categoricalKeys) {
      if (!facets[key].acceptMultiple) continue;

      /*if (facets[key].acceptMultiple) {
        console.log('[multi debug]', key, {
          residualWords,
          entries: Array.from(multiScores[key]?.entries() ?? []),
          thresholds: this.thresholds.multi,
        });
      }*/

      const entries = Array.from(multiScores[key]?.entries() ?? []).sort((a, b) => b[1] - a[1]);
      if (!entries.length) {
        result[key] = [];
        continue;
      }

      const topScore = entries[0][1];
      const filtered = entries
        .filter(([, score]) => score >= multiMinScore && topScore - score <= marginFromTop)
        .slice(0, maxItems)
        .map(([value]) => value);

      result[key] = filtered;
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

import type { FacetDefinition } from './prompt.js';

export interface FacetSchema extends FacetDefinition {
  /** Type attendu pour forcer la conversion ou rejeter les erreurs (défaut: 'string') */
  type?: 'string' | 'number' | 'boolean';
  synonyms?: Record<string, string[]>;
}

export interface SemanticThresholds {
  single: {
    minScore: number;
    contrast: number;
  };
  multi: {
    minScore: number;
    marginFromTop: number;
    maxItems: number;
  };
}

export const DEFAULT_THRESHOLDS: SemanticThresholds = {
  single: { minScore: 0.35, contrast: 0.05 },
  multi: { minScore: 0.45, marginFromTop: 0.08, maxItems: 3 },
};

export function sanitizeExtractedFacets<T extends Record<string, any>>(
  rawResult: unknown,
  schema?: Record<string, FacetSchema>
): T {
  // 1. Vérifier que le modèle a bien retourné un objet plain
  if (!rawResult || typeof rawResult !== 'object' || Array.isArray(rawResult)) {
    return {} as T;
  }

  // Si l'utilisateur a fourni un systemPrompt brut sans schéma, on renvoie tel quel
  if (!schema) {
    return rawResult as T;
  }

  const cleanResult: Record<string, any> = {};

  const coerceSingleValue = (
    val: unknown,
    def: FacetSchema
  ): string | number | boolean | null => {
    if (val === null || val === undefined || val === '') return null;

    const expectedType = def.type ?? 'string';
    let typedValue: string | number | boolean | null = null;

    if (expectedType === 'number') {
      const num =
        typeof val === 'number'
          ? val
          : parseFloat(String(val).replace(',', '.').replace(/[^\d.-]/g, ''));
      if (!Number.isNaN(num)) typedValue = num;
    } else if (expectedType === 'boolean') {
      if (typeof val === 'boolean') typedValue = val;
      else if (String(val).toLowerCase() === 'true') typedValue = true;
      else if (String(val).toLowerCase() === 'false') typedValue = false;
    } else {
      typedValue = String(val).trim();
    }

    if (typedValue === null || typedValue === '') return null;

    if (def.allowedValues && def.allowedValues.length > 0) {
      const normalizedInput = normalizeStr(String(typedValue));
      const matchedAllowed = def.allowedValues.find(
        (allowed) => normalizeStr(String(allowed)) === normalizedInput
      );
      if (matchedAllowed === undefined) return null;
      return matchedAllowed;
    }

    return typedValue;
  };

  for (const [key, rawValue] of Object.entries(rawResult)) {
    const def = schema[key];
    if (!def || rawValue === null || rawValue === undefined || rawValue === '') {
      continue;
    }

    if (def.acceptMultiple) {
      const items = Array.isArray(rawValue) ? rawValue : [rawValue];
      const cleanedItems: Array<string | number | boolean> = [];

      for (const item of items) {
        const coerced = coerceSingleValue(item, def);
        if (coerced !== null && !cleanedItems.includes(coerced)) {
          cleanedItems.push(coerced);
        }
      }

      if (cleanedItems.length > 0) {
        cleanResult[key] = cleanedItems;
      }
      continue;
    }

    const coerced = coerceSingleValue(rawValue, def);
    if (coerced !== null) {
      cleanResult[key] = coerced;
    }
  }

  return cleanResult as T;
}

/** Supprime les accents et met en minuscules pour comparer "noire" / "Noir" ou "cote d'or" / "Côte-d'Or" */
function normalizeStr(str: string): string {
  return str
    .toLowerCase()
    .normalize('NFD')
    .replace(/[\u0300-\u036f]/g, '')
    .trim();
}

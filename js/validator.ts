import type { FacetDefinition } from './prompt.js';

export interface FacetSchema extends FacetDefinition {
  /** Type attendu pour forcer la conversion ou rejeter les erreurs (défaut: 'string') */
  type?: 'string' | 'number' | 'boolean';
  synonyms?: Record<string, string[]>;
}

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

  for (const [key, rawValue] of Object.entries(rawResult)) {
    // 2. Filtrer les clés hallucinées (absentes du schéma) ou valeurs vides
    const def = schema[key];
    if (!def || rawValue === null || rawValue === undefined || rawValue === '') {
      continue;
    }

    // 3. Normalisation du type (string, number, boolean)
    let typedValue: string | number | boolean | null = null;
    const expectedType = def.type ?? 'string';

    if (expectedType === 'number') {
      const num = typeof rawValue === 'number'
        ? rawValue
        : parseFloat(String(rawValue).replace(',', '.').replace(/[^\d.-]/g, ''));
      if (!Number.isNaN(num)) typedValue = num;
    } else if (expectedType === 'boolean') {
      if (typeof rawValue === 'boolean') typedValue = rawValue;
      else if (String(rawValue).toLowerCase() === 'true') typedValue = true;
      else if (String(rawValue).toLowerCase() === 'false') typedValue = false;
    } else {
      typedValue = String(rawValue).trim();
    }

    if (typedValue === null || typedValue === '') continue;

    // 4. Vérification stricte des allowedValues (insensible à la casse et aux accents)
    if (def.allowedValues && def.allowedValues.length > 0) {
      const normalizedInput = normalizeStr(String(typedValue));
      const matchedAllowed = def.allowedValues.find(
        (allowed) => normalizeStr(String(allowed)) === normalizedInput
      );

      // Si la valeur n'est pas dans la liste autorisée, on la rejette
      if (matchedAllowed === undefined) {
        continue;
      }
      // On remplace par la valeur exacte du schéma (ex: "noir" -> "Noir")
      typedValue = matchedAllowed;
    }

    cleanResult[key] = typedValue;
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

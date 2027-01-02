export interface FacetDefinition {
  /** Description courte ou type attendu (ex: "string", "number", "boolean") */
  description: string;
  /** Liste optionnelle des valeurs exactes autorisées (ex: ["Noir", "Blanc", "Rouge"]) */
  allowedValues?: (string | number)[];
  acceptMultiple?: boolean;
}

export function buildFacetSystemPrompt(facets: Record<string, FacetDefinition>): string {
  const schemaLines = Object.entries(facets).map(([key, def]) => {
    const vals = def.allowedValues?.length ? `[${def.allowedValues.join('|')}]` : def.description;
    return `${key}: ${vals}`;
  });

  return `Extrais les filtres en JSON strict. Omets les clés absentes.
Clés:
${schemaLines.join('\n')}
Ex: "veste nike noire <80€" -> {"marque":"Nike","couleur":"Noir","prix_max":80}
Ex: "cadeau" -> {}`;
}

const extractor = new NaturalFacetExtractor({
  systemPrompt: 'Extrais les filtres JSON : marque, couleur, prix_max.',
});

await extractor.init({
  modelUrl: 'https://huggingface.co',
  tokenizerUrl: 'https://huggingface.co',
  onProgress: ({ file, percentage, loaded, total }) => {
    if (file === 'model') {
      const mbLoaded = (loaded / 1024 / 1024).toFixed(1);
      const mbTotal = (total / 1024 / 1024).toFixed(1);
      console.log(`Chargement du modèle : ${percentage}% (${mbLoaded} / ${mbTotal} Mo)`);
    }
  },
});

const filters = await extractor.extract('veste nike noire moins de 80 euros');
console.log(filters); // { marque: "Nike", couleur: "noire", prix_max: 80 }

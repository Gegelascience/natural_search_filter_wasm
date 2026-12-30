use anyhow::Result;
use candle_core::{quantized::gguf_file, Device, Tensor};
use candle_transformers::generation::LogitsProcessor;
use candle_transformers::models::quantized_qwen2::ModelWeights;
use std::io::Cursor;
use tokenizers::Tokenizer;
use wasm_bindgen::prelude::*;

#[wasm_bindgen]
pub struct FacetLlm {
    model: ModelWeights,
    tokenizer: Tokenizer,
    device: Device,
}

#[wasm_bindgen]
impl FacetLlm {
    #[wasm_bindgen(constructor)]
    pub fn new(gguf_bytes: &[u8], tokenizer_bytes: &[u8]) -> Result<FacetLlm, JsError> {
        let device = Device::Cpu;
        let mut cursor = Cursor::new(gguf_bytes);
        let content = gguf_file::Content::read(&mut cursor)
            .map_err(|e| JsError::new(&e.to_string()))?;
        
        let model = ModelWeights::from_gguf(content, &mut cursor, &device)
            .map_err(|e| JsError::new(&e.to_string()))?;
            
        let tokenizer = Tokenizer::from_bytes(tokenizer_bytes)
            .map_err(|e| JsError::new(&e.to_string()))?;

        Ok(Self { model, tokenizer, device })
    }

    pub fn extract_facets(&mut self, system_prompt: &str, user_query: &str) -> Result<String, JsError> {
        // Format ChatML standard pour Qwen2.5 / SmolLM2
        let prompt = format!(
            "<|im_start|>system\n{}<|im_end|>\n<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n{{",
            system_prompt, user_query
        );

        let tokens = self.tokenizer
            .encode(prompt, true)
            .map_err(|e| JsError::new(&e.to_string()))?;
            
        let mut token_ids = tokens.get_ids().to_vec();
        // Température à None (0.0) pour un JSON strict et reproductible
        let mut logits_processor = LogitsProcessor::new(42, None, None);
        let eos_token = self.tokenizer.token_to_id("<|im_end|>").unwrap_or(151645);
        
        // On amorce la réponse avec '{' pour forcer la sortie JSON
        let mut output_json = String::from("{");

        // Boucle de génération (limitée à 128 tokens pour la rapidité)
        for index in 0..128 {
            let context_size = if index > 0 { 1 } else { token_ids.len() };
            let start_pos = token_ids.len().saturating_sub(context_size);
            let input = Tensor::new(&token_ids[start_pos..], &self.device)
                .map_err(|e| JsError::new(&e.to_string()))?
                .unsqueeze(0)
                .map_err(|e| JsError::new(&e.to_string()))?;

            let logits = self.model.forward(&input, start_pos)
                .map_err(|e| JsError::new(&e.to_string()))?
                .squeeze(0)
                .map_err(|e| JsError::new(&e.to_string()))?;

            let next_token = logits_processor.sample(&logits)
                .map_err(|e| JsError::new(&e.to_string()))?;

            if next_token == eos_token {
                break;
            }

            token_ids.push(next_token);
            if let Ok(text) = self.tokenizer.decode(&[next_token], true) {
                output_json.push_str(&text);
                // Arrêt anticipé dès que l'objet JSON est fermé
                if output_json.ends_with('}') && output_json.matches('{').count() == output_json.matches('}').count() {
                    break;
                }
            }
        }

        Ok(output_json)
    }
}

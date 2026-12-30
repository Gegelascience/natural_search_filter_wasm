use anyhow::Result;
use candle_core::{quantized::gguf_file, DType, Device, Tensor};
use candle_nn::VarBuilder;
use candle_transformers::generation::LogitsProcessor;
use candle_transformers::models::xlm_roberta::{Config as RobertaConfig, XLMRobertaModel};
use candle_transformers::models::quantized_qwen2::ModelWeights as QwenWeights;
use std::io::Cursor;
use tokenizers::Tokenizer;
use wasm_bindgen::prelude::*;

// ==========================================
// MODE 1 : BI-ENCODER SÉMANTIQUE (BERT)
// ==========================================
#[wasm_bindgen]
pub struct SemanticFacetExtractor {
    model: XLMRobertaModel,
    tokenizer: Tokenizer,
    device: Device,
}

#[wasm_bindgen]
impl SemanticFacetExtractor {
    #[wasm_bindgen(constructor)]
    pub fn new(weights_bytes: &[u8], config_json: &str, tokenizer_bytes: &[u8]) -> Result<Self, JsError> {
        let device = Device::Cpu;
        let config: RobertaConfig = serde_json::from_str(config_json)
            .map_err(|e| JsError::new(&e.to_string()))?;
        let vb = VarBuilder::from_buffered_safetensors(weights_bytes.to_vec(), DType::F32, &device)
            .map_err(|e| JsError::new(&e.to_string()))?;
        let model = XLMRobertaModel::new(&config, vb)
            .map_err(|e| JsError::new(&e.to_string()))?;
        let tokenizer = Tokenizer::from_bytes(tokenizer_bytes)
            .map_err(|e| JsError::new(&e.to_string()))?;

        Ok(Self { model, tokenizer, device })
    }

        pub fn embed(&self, text: &str) -> Result<Vec<f32>, JsError> {
        let encoding = self.tokenizer.encode(text, true)
            .map_err(|e| JsError::new(&e.to_string()))?;
        let ids = encoding.get_ids();
        let seq_len = ids.len();

        let token_ids = Tensor::new(ids, &self.device)
            .map_err(|e| JsError::new(&e.to_string()))?
            .unsqueeze(0)
            .map_err(|e| JsError::new(&e.to_string()))?;
        let token_type_ids = token_ids.zeros_like()
            .map_err(|e| JsError::new(&e.to_string()))?;
        let attention_mask = Tensor::ones((1, seq_len), DType::U8, &self.device)
            .map_err(|e| JsError::new(&e.to_string()))?;

        let embeddings = self.model.forward(
            &token_ids,
            &attention_mask,
            &token_type_ids,
            None,
            None,
            None,
        )
        .map_err(|e| JsError::new(&e.to_string()))?;

        // Exclure <s> (index 0) et </s> (index seq_len - 1) si la séquence fait plus de 2 tokens !
        let token_embeddings = if seq_len > 2 {
            embeddings.narrow(1, 1, seq_len - 2).map_err(|e| JsError::new(&e.to_string()))?
        } else {
            embeddings
        };
        let active_len = if seq_len > 2 { seq_len - 2 } else { seq_len };

        // Mean pooling uniquement sur les vrais mots
        let pooled = (token_embeddings.sum(1).map_err(|e| JsError::new(&e.to_string()))? / (active_len as f64))
            .map_err(|e| JsError::new(&e.to_string()))?
            .squeeze(0)
            .map_err(|e| JsError::new(&e.to_string()))?;

        // Normalisation L2
        let norm = pooled.sqr().and_then(|t| t.sum_all()).and_then(|t| t.sqrt())
            .map_err(|e| JsError::new(&e.to_string()))?;
        let normalized = pooled.broadcast_div(&norm)
            .map_err(|e| JsError::new(&e.to_string()))?;

        normalized.to_vec1::<f32>().map_err(|e| JsError::new(&e.to_string()))
    }

}

// ==========================================
// MODE 2 : LLM GÉNÉRATIF (QWEN2 GGUF)
// ==========================================
#[wasm_bindgen]
pub struct GenerativeFacetLlm {
    model: QwenWeights,
    tokenizer: Tokenizer,
    device: Device,
}

#[wasm_bindgen]
impl GenerativeFacetLlm {
    #[wasm_bindgen(constructor)]
    pub fn new(gguf_bytes: &[u8], tokenizer_bytes: &[u8]) -> Result<Self, JsError> {
        let device = Device::Cpu;
        let mut cursor = Cursor::new(gguf_bytes);
        let content = gguf_file::Content::read(&mut cursor)
            .map_err(|e| JsError::new(&e.to_string()))?;
        let model = QwenWeights::from_gguf(content, &mut cursor, &device)
            .map_err(|e| JsError::new(&e.to_string()))?;
        let tokenizer = Tokenizer::from_bytes(tokenizer_bytes)
            .map_err(|e| JsError::new(&e.to_string()))?;

        Ok(Self { model, tokenizer, device })
    }

    pub fn extract_facets(&mut self, system_prompt: &str, user_query: &str) -> Result<String, JsError> {
        let prompt = format!(
            "<|im_start|>system\n{}<|im_end|>\n<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n{{",
            system_prompt, user_query
        );

        let tokens = self.tokenizer.encode(prompt, true)
            .map_err(|e| JsError::new(&e.to_string()))?;
        let mut token_ids = tokens.get_ids().to_vec();
        let mut logits_processor = LogitsProcessor::new(42, None, None);
        let eos_token = self.tokenizer.token_to_id("<|im_end|>").unwrap_or(151645);
        let mut output_json = String::from("{");

        for index in 0..48 {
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
                if text.contains('}') {
                    break;
                }
            }
        }
        Ok(output_json)
    }
}

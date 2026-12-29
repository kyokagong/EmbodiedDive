use std::path::PathBuf;

use serde::Deserialize;
use serde_json::Value;

use video_agent_gateway::qwen4_codec::{EncodeOptions, Qwen4Codec, ReasoningEffort};

#[derive(Debug, Deserialize)]
struct GoldenFile {
    schema: String,
    vocab_size: usize,
    eos_token_id: u32,
    pad_token_id: u32,
    cases: Vec<GoldenCase>,
}

#[derive(Debug, Deserialize)]
struct GoldenCase {
    name: String,
    messages: Vec<Value>,
    tools: Option<Vec<Value>>,
    add_generation_prompt: bool,
    reasoning_effort: Option<String>,
    enable_thinking: Option<bool>,
    preserve_thinking: bool,
    expected_rendered_string: String,
    expected_token_ids: Vec<u32>,
    #[serde(default)]
    strip_trailing_tokens: Option<usize>,
    #[serde(default)]
    expected_warm_stripped_ids: Option<Vec<u32>>,
}

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .to_path_buf()
}

fn load_real_codec() -> Qwen4Codec {
    let model_dir = std::env::var("QWEN4_MODEL_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|_| PathBuf::from("/data/kk/models/Qwen/Qwen4-35B-A3B-FP8"));
    let tiktoken_path = model_dir.join("tiktoken.model");
    let cfg_path = model_dir.join("tokenizer_config.json");
    Qwen4Codec::load(&tiktoken_path, &cfg_path).expect("failed to load real Qwen4 tiktoken model")
}

#[test]
fn qwen4_codec_matches_python_golden_bit_for_bit() {
    let golden_path = repo_root().join("tests/golden/qwen4_chat_golden.json");
    let raw = std::fs::read_to_string(&golden_path)
        .unwrap_or_else(|e| panic!("failed to read {}: {e}", golden_path.display()));
    let golden: GoldenFile = serde_json::from_str(&raw).expect("failed to parse golden JSON");
    assert_eq!(golden.schema, "qwen4.chat.golden/v1");

    let codec = load_real_codec();
    assert_eq!(codec.vocab_size(), golden.vocab_size);
    assert_eq!(codec.eos_token_id, golden.eos_token_id);
    assert_eq!(codec.pad_token_id, golden.pad_token_id);

    for case in &golden.cases {
        let effort = case
            .reasoning_effort
            .as_deref()
            .map(|s| ReasoningEffort::parse(s).unwrap());
        let opts = EncodeOptions {
            add_generation_prompt: case.add_generation_prompt,
            enable_thinking: case.enable_thinking,
            reasoning_effort: effort,
            preserve_thinking: case.preserve_thinking,
        };

        let rust_rendered = codec
            .render_string(&case.messages, case.tools.as_deref(), &opts)
            .unwrap_or_else(|e| panic!("case '{}' render_string failed: {e}", case.name));
        assert_eq!(
            rust_rendered, case.expected_rendered_string,
            "rendered string mismatch on golden case '{}'",
            case.name
        );

        let rust_ids = codec
            .render_tokens(&case.messages, case.tools.as_deref(), &opts)
            .unwrap_or_else(|e| panic!("case '{}' render_tokens failed: {e}", case.name));
        assert_eq!(
            rust_ids, case.expected_token_ids,
            "token ID mismatch on golden case '{}' (rust len={}, python len={})",
            case.name,
            rust_ids.len(),
            case.expected_token_ids.len()
        );

        if let (Some(2), Some(ref expected_warm)) =
            (case.strip_trailing_tokens, &case.expected_warm_stripped_ids)
        {
            let warm_ids = codec
                .render_warm_input_ids(
                    &case.messages,
                    case.tools.as_deref(),
                    effort.unwrap_or(ReasoningEffort::Off),
                )
                .unwrap();
            assert_eq!(
                &warm_ids, expected_warm,
                "warm stripped token IDs mismatch on case '{}'",
                case.name
            );
        }
    }
}

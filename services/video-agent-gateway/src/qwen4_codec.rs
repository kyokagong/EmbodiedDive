//! Pure-Rust Qwen4 BPE tokenizer + Qwen4ChatEncoder (`EncodeSegment` IR).
//!
//! Faithfully mirrors `/data/kk/models/Qwen/Qwen4-35B-A3B-FP8/tokenization_qwen4.py`
//! and `encoding_qwen4.py` so that `render_tokens(...)` produces 100% bit-exact
//! token IDs identical to the official Python implementation.

use std::collections::HashMap;
use std::fs;
use std::path::Path;

use anyhow::{bail, Context, Result};
use base64::engine::general_purpose::STANDARD as BASE64;
use base64::Engine;
use rustc_hash::FxHashMap;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use tiktoken_rs::CoreBPE;

pub const IM_START: &str = "<|im_start|>";
pub const IM_END: &str = "<|im_end|>";
pub const TOOL_CALL_O: &str = "<tool_call>";
pub const TOOL_CALL_C: &str = "</tool_call>";
pub const THINK_O: &str = "<think>";
pub const THINK_C: &str = "</think>";
pub const VISION_START: &str = "<|vision_start|>";
pub const VISION_END: &str = "<|vision_end|>";
pub const IMAGE_PAD: &str = "<|image_pad|>";
pub const VIDEO_PAD: &str = "<|video_pad|>";
pub const AUDIO_START: &str = "<|audio_start|>";
pub const AUDIO_END: &str = "<|audio_end|>";
pub const AUDIO_PAD: &str = "<|audio_pad|>";

pub const EXPECTED_VOCAB_SIZE: usize = 248_320;
pub const NUM_RESERVED_SPECIAL_TOKENS: usize = 276;
pub const IM_END_TOKEN_ID: u32 = 248_046;
pub const NEWLINE_TOKEN_ID: u32 = 198;

pub const QWEN4_PAT_STR: &str = concat!(
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)",
    r"|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+",
    r"|\p{N}",
    r"| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*",
    r"|\s*[\r\n]+",
    r"|\s+(?!\S)",
    r"|\s+"
);

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ReasoningEffort {
    Off,
    Low,
    High,
    Xhigh,
}

impl ReasoningEffort {
    pub fn parse(s: &str) -> Result<Self> {
        match s {
            "off" => Ok(Self::Off),
            "low" => Ok(Self::Low),
            "high" => Ok(Self::High),
            "xhigh" => Ok(Self::Xhigh),
            other => bail!(
                "unsupported reasoning_effort value: '{other}', expected one of off/low/high/xhigh"
            ),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::Low => "low",
            Self::High => "high",
            Self::Xhigh => "xhigh",
        }
    }

    pub fn instruction(self) -> String {
        format!("Reasoning effort is set to {}.", self.as_str())
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EncodeSegment {
    pub text: String,
    pub allow_special: bool,
    pub trainable: bool,
    pub tag: &'static str,
}

#[derive(Debug, Clone)]
pub struct EncodeOptions {
    pub add_generation_prompt: bool,
    pub enable_thinking: Option<bool>,
    pub reasoning_effort: Option<ReasoningEffort>,
    pub preserve_thinking: bool,
}

impl Default for EncodeOptions {
    fn default() -> Self {
        Self {
            add_generation_prompt: false,
            enable_thinking: None,
            reasoning_effort: None,
            preserve_thinking: true,
        }
    }
}

#[derive(Debug, Deserialize)]
struct TokenizerConfigFile {
    #[serde(default)]
    added_tokens_decoder: HashMap<String, AddedTokenEntry>,
}

#[derive(Debug, Deserialize)]
struct AddedTokenEntry {
    content: String,
}

pub struct Qwen4Codec {
    bpe: CoreBPE,
    vocab_size: usize,
    pub eos_token_id: u32,
    pub pad_token_id: u32,
}

impl Qwen4Codec {
    /// Load `tiktoken.model` (248,044 base ranks) + `tokenizer_config.json` (276 special/reserved slots).
    pub fn load(tiktoken_model_path: &Path, tokenizer_config_path: &Path) -> Result<Self> {
        let raw_bpe = fs::read_to_string(tiktoken_model_path).with_context(|| {
            format!(
                "failed to read tiktoken.model at {}",
                tiktoken_model_path.display()
            )
        })?;

        let mut mergeable_ranks: FxHashMap<Vec<u8>, u32> = FxHashMap::default();
        for (line_no, line) in raw_bpe.lines().enumerate() {
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            let mut parts = trimmed.split_whitespace();
            let b64 = parts
                .next()
                .ok_or_else(|| anyhow::anyhow!("malformed tiktoken.model line {}", line_no + 1))?;
            let rank_str = parts
                .next()
                .ok_or_else(|| anyhow::anyhow!("missing rank at line {}", line_no + 1))?;
            let token_bytes = BASE64
                .decode(b64)
                .with_context(|| format!("invalid base64 at line {}", line_no + 1))?;
            let rank: u32 = rank_str
                .parse()
                .with_context(|| format!("invalid rank integer at line {}", line_no + 1))?;
            mergeable_ranks.insert(token_bytes, rank);
        }

        let num_base_tokens = mergeable_ranks.len();
        let cfg_raw = fs::read_to_string(tokenizer_config_path).with_context(|| {
            format!(
                "failed to read tokenizer_config.json at {}",
                tokenizer_config_path.display()
            )
        })?;
        let cfg: TokenizerConfigFile = serde_json::from_str(&cfg_raw)
            .with_context(|| "failed to parse tokenizer_config.json")?;

        let mut known_specials: HashMap<usize, String> = HashMap::new();
        for (id_str, entry) in cfg.added_tokens_decoder {
            if let Ok(id) = id_str.parse::<usize>() {
                known_specials.insert(id, entry.content);
            }
        }

        let first_special = num_base_tokens;
        let final_vocab_size = first_special + NUM_RESERVED_SPECIAL_TOKENS;
        if final_vocab_size != EXPECTED_VOCAB_SIZE {
            bail!(
                "unexpected Qwen4 vocabulary size: {} (expected {})",
                final_vocab_size,
                EXPECTED_VOCAB_SIZE
            );
        }

        let mut special_tokens: FxHashMap<String, u32> = FxHashMap::default();
        for token_id in first_special..final_vocab_size {
            let text = known_specials
                .get(&token_id)
                .cloned()
                .unwrap_or_else(|| format!("<|reserved_token_{token_id}|>"));
            special_tokens.insert(text, token_id as u32);
        }

        let eos_token_id = *special_tokens
            .get(IM_END)
            .ok_or_else(|| anyhow::anyhow!("missing {IM_END} special token"))?;
        let pad_token_id = *special_tokens
            .get("<|endoftext|>")
            .ok_or_else(|| anyhow::anyhow!("missing <|endoftext|> special token"))?;

        let bpe = CoreBPE::new(mergeable_ranks, special_tokens, QWEN4_PAT_STR)
            .map_err(|e| anyhow::anyhow!("failed to build Qwen4 CoreBPE: {e}"))?;

        Ok(Self {
            bpe,
            vocab_size: final_vocab_size,
            eos_token_id,
            pad_token_id,
        })
    }

    pub fn vocab_size(&self) -> usize {
        self.vocab_size
    }

    pub fn tokenize_segment(&self, text: &str, allow_special: bool) -> Vec<u32> {
        if text.is_empty() {
            return Vec::new();
        }
        if allow_special {
            self.bpe.encode_with_special_tokens(text)
        } else {
            self.bpe.encode_ordinary(text)
        }
    }

    pub fn decode(&self, token_ids: &[u32]) -> Result<String> {
        self.bpe
            .decode(token_ids.to_vec())
            .map_err(|e| anyhow::anyhow!("tiktoken decode failed: {e}"))
    }

    pub fn encode_segments(
        &self,
        messages: &[Value],
        tools: Option<&[Value]>,
        opts: &EncodeOptions,
    ) -> Result<Vec<EncodeSegment>> {
        Qwen4ChatEncoder::encode(messages, tools, opts)
    }

    pub fn render_string(
        &self,
        messages: &[Value],
        tools: Option<&[Value]>,
        opts: &EncodeOptions,
    ) -> Result<String> {
        let segs = self.encode_segments(messages, tools, opts)?;
        let mut out = String::new();
        for s in segs {
            out.push_str(&s.text);
        }
        Ok(out)
    }

    pub fn render_tokens(
        &self,
        messages: &[Value],
        tools: Option<&[Value]>,
        opts: &EncodeOptions,
    ) -> Result<Vec<u32>> {
        let segs = self.encode_segments(messages, tools, opts)?;
        let mut ids = Vec::new();
        for s in segs {
            if !s.text.is_empty() {
                ids.extend(self.tokenize_segment(&s.text, s.allow_special));
            }
        }
        Ok(ids)
    }

    /// Stage A (Async Prefill-Warm): encode with `add_generation_prompt=false`,
    /// then strip the trailing 2 closing tokens (`<|im_end|>` 248046, `\n` 198) so
    /// Stage B (`decision_input_ids`) is guaranteed to be a 100% strict prefix extension.
    pub fn render_warm_input_ids(
        &self,
        messages: &[Value],
        tools: Option<&[Value]>,
        effort: ReasoningEffort,
    ) -> Result<Vec<u32>> {
        let mut ids = self.render_tokens(
            messages,
            tools,
            &EncodeOptions {
                add_generation_prompt: false,
                enable_thinking: None,
                reasoning_effort: Some(effort),
                preserve_thinking: true,
            },
        )?;
        if ids.len() < 2
            || ids[ids.len() - 2] != self.eos_token_id
            || ids[ids.len() - 1] != NEWLINE_TOKEN_ID
        {
            bail!(
                "warm_input_ids invariant violation: expected trailing [<|im_end|>({}), '\\n'({})], got {:?}",
                self.eos_token_id,
                NEWLINE_TOKEN_ID,
                &ids[ids.len().saturating_sub(2)..]
            );
        }
        ids.truncate(ids.len() - 2);
        Ok(ids)
    }

    /// Stage B (Decision): encode with `add_generation_prompt=true` and strictly assert
    /// `decision_ids.starts_with(warm_ids)` when a warm prefix exists.
    pub fn render_decision_input_ids(
        &self,
        messages: &[Value],
        tools: Option<&[Value]>,
        effort: ReasoningEffort,
        expected_warm_prefix: Option<&[u32]>,
    ) -> Result<Vec<u32>> {
        let decision_ids = self.render_tokens(
            messages,
            tools,
            &EncodeOptions {
                add_generation_prompt: true,
                enable_thinking: None,
                reasoning_effort: Some(effort),
                preserve_thinking: true,
            },
        )?;
        if let Some(prefix) = expected_warm_prefix {
            if !decision_ids.starts_with(prefix) {
                bail!(
                    "MambaRadixCache prefix invariant violated: decision_input_ids (len={}) does not start with warm_input_ids (len={})",
                    decision_ids.len(),
                    prefix.len()
                );
            }
        }
        Ok(decision_ids)
    }
}

/// Pure-Rust implementation of `Qwen4ChatEncoder` matching `encoding_qwen4.py`.
pub struct Qwen4ChatEncoder;

impl Qwen4ChatEncoder {
    pub fn normalize_thinking_controls(
        enable_thinking: Option<bool>,
        reasoning_effort: Option<ReasoningEffort>,
    ) -> Result<ReasoningEffort> {
        match (enable_thinking, reasoning_effort) {
            (None, None) => Ok(ReasoningEffort::High),
            (None, Some(e)) => Ok(e),
            (Some(false), None) | (Some(false), Some(ReasoningEffort::Off)) => {
                Ok(ReasoningEffort::Off)
            }
            (Some(true), None) => Ok(ReasoningEffort::High),
            (Some(true), Some(ReasoningEffort::Low)) => Ok(ReasoningEffort::Low),
            (Some(true), Some(ReasoningEffort::High)) => Ok(ReasoningEffort::High),
            (Some(true), Some(ReasoningEffort::Xhigh)) => Ok(ReasoningEffort::Xhigh),
            _ => bail!(
                "conflict thinking settings: enable_thinking={enable_thinking:?} reasoning_effort={reasoning_effort:?}"
            ),
        }
    }

    pub fn normalize_messages(messages: &[Value], preserve_thinking: bool) -> Result<Vec<Value>> {
        let mut msgs: Vec<Value> = messages.to_vec();

        for m in &mut msgs {
            let obj = m
                .as_object_mut()
                .ok_or_else(|| anyhow::anyhow!("message must be a JSON object"))?;
            let role = obj
                .get("role")
                .and_then(Value::as_str)
                .ok_or_else(|| anyhow::anyhow!("message missing string role"))?
                .to_string();

            let normalized_role = if role == "developer" {
                obj.insert("role".to_string(), Value::String("system".to_string()));
                "system"
            } else {
                role.as_str()
            };

            if !matches!(normalized_role, "system" | "user" | "assistant" | "tool") {
                bail!("unsupported message role: '{normalized_role}'");
            }

            if !obj.contains_key("reasoning_content") {
                if let Some(reasoning) = obj.remove("reasoning") {
                    obj.insert("reasoning_content".to_string(), reasoning);
                }
            }
        }

        if !preserve_thinking {
            let last_user = msgs
                .iter()
                .rposition(|m| m.get("role").and_then(Value::as_str) == Some("user"));
            if let Some(last_u) = last_user {
                for (i, m) in msgs.iter_mut().enumerate() {
                    if i < last_u && m.get("role").and_then(Value::as_str) == Some("assistant") {
                        if let Some(obj) = m.as_object_mut() {
                            obj.insert("reasoning_content".to_string(), Value::Array(Vec::new()));
                        }
                    }
                }
            }
        }

        Ok(Self::reorder_tool_results(msgs))
    }

    pub fn encode(
        messages: &[Value],
        tools: Option<&[Value]>,
        opts: &EncodeOptions,
    ) -> Result<Vec<EncodeSegment>> {
        let effort =
            Self::normalize_thinking_controls(opts.enable_thinking, opts.reasoning_effort)?;
        let mut msgs = Self::normalize_messages(messages, opts.preserve_thinking)?;
        let tools_norm = Self::normalize_tools(tools)?;

        // Always prepend reasoning effort instruction as leading system turn
        let mut effort_msg = Map::new();
        effort_msg.insert("role".to_string(), Value::String("system".to_string()));
        effort_msg.insert("content".to_string(), Value::String(effort.instruction()));
        msgs.insert(0, Value::Object(effort_msg));

        // Decide where tools go
        let tools_target = if !tools_norm.is_empty() {
            if msgs
                .first()
                .and_then(|m| m.get("role"))
                .and_then(Value::as_str)
                == Some("system")
            {
                Some(0usize)
            } else {
                let mut empty_sys = Map::new();
                empty_sys.insert("role".to_string(), Value::String("system".to_string()));
                empty_sys.insert("content".to_string(), Value::String(String::new()));
                msgs.insert(0, Value::Object(empty_sys));
                Some(0usize)
            }
        } else {
            None
        };

        let mut segs: Vec<EncodeSegment> = Vec::new();
        for (i, m) in msgs.iter().enumerate() {
            let role = m.get("role").and_then(Value::as_str).unwrap_or("");
            match role {
                "system" => {
                    let t_slice = if tools_target == Some(i) {
                        Some(tools_norm.as_slice())
                    } else {
                        None
                    };
                    Self::render_system(&mut segs, m, t_slice)?;
                }
                "user" => Self::render_user(&mut segs, m)?,
                "assistant" => Self::render_assistant(&mut segs, m, effort == ReasoningEffort::Off)?,
                "tool" => Self::render_tool(&mut segs, m)?,
                other => bail!("unsupported message role: '{other}'"),
            }
        }

        if opts.add_generation_prompt {
            Self::sp(&mut segs, format!("{IM_START}assistant\n"), "gen", false);
            Self::sp(&mut segs, THINK_O, "gen", false);
            if effort == ReasoningEffort::Off {
                Self::sp(&mut segs, THINK_C, "gen", false);
            }
        }

        Ok(segs)
    }

    fn sp(segs: &mut Vec<EncodeSegment>, text: impl Into<String>, tag: &'static str, trainable: bool) {
        let s = text.into();
        if s.is_empty() {
            return;
        }
        segs.push(EncodeSegment {
            text: s,
            allow_special: true,
            trainable,
            tag,
        });
    }

    fn dt(segs: &mut Vec<EncodeSegment>, text: impl Into<String>, tag: &'static str, trainable: bool) {
        let s = text.into();
        if s.is_empty() {
            return;
        }
        segs.push(EncodeSegment {
            text: s,
            allow_special: false,
            trainable,
            tag,
        });
    }

    fn render_system(
        segs: &mut Vec<EncodeSegment>,
        m: &Value,
        tools_norm: Option<&[Value]>,
    ) -> Result<()> {
        Self::sp(segs, format!("{IM_START}system\n"), "sys/role", false);
        let mut content_segs = Vec::new();
        Self::render_content(&mut content_segs, m.get("content"), "sys/content", false)?;
        let has_content_text = content_segs.iter().any(|s| !s.text.is_empty());
        segs.extend(content_segs);
        if let Some(tools) = tools_norm {
            if !tools.is_empty() {
                if has_content_text {
                    Self::sp(segs, "\n\n", "sys/sep", false);
                }
                Self::render_tools_block(segs, tools);
            }
        }
        Self::sp(segs, format!("{IM_END}\n"), "sys/role", false);
        Ok(())
    }

    fn render_user(segs: &mut Vec<EncodeSegment>, m: &Value) -> Result<()> {
        Self::sp(segs, format!("{IM_START}user\n"), "user/role", false);
        Self::render_content(segs, m.get("content"), "user/content", false)?;
        Self::sp(segs, format!("{IM_END}\n"), "user/role", false);
        Ok(())
    }

    fn render_tool(segs: &mut Vec<EncodeSegment>, m: &Value) -> Result<()> {
        Self::sp(segs, format!("{IM_START}tool\n"), "tool/role", false);
        Self::render_content(segs, m.get("content"), "tool/content", false)?;
        Self::sp(segs, format!("\n{IM_END}\n"), "tool/role", false);
        Ok(())
    }

    fn render_assistant(
        segs: &mut Vec<EncodeSegment>,
        m: &Value,
        thinking_off: bool,
    ) -> Result<()> {
        Self::sp(segs, format!("{IM_START}assistant\n"), "asst/role", false);
        let mut content_block = Vec::new();
        Self::render_content(&mut content_block, m.get("content"), "asst/content", true)?;

        for seg in &mut content_block {
            if seg.text.is_empty() {
                continue;
            }
            if seg.allow_special {
                break;
            }
            seg.text = seg.text.trim_start().to_string();
            if !seg.text.is_empty() {
                break;
            }
        }
        for seg in content_block.iter_mut().rev() {
            if seg.text.is_empty() {
                continue;
            }
            if seg.allow_special {
                break;
            }
            seg.text = seg.text.trim_end().to_string();
            if !seg.text.is_empty() {
                break;
            }
        }

        let reasoning_text = Self::reasoning_to_text(m.get("reasoning_content"))
            .trim()
            .to_string();
        Self::sp(segs, THINK_O, "asst/think", false);
        Self::dt(segs, reasoning_text.clone(), "asst/think", true);
        Self::sp(
            segs,
            THINK_C,
            "asst/think",
            !(thinking_off && reasoning_text.is_empty()),
        );

        if !content_block.is_empty() {
            segs.extend(content_block);
        }

        if let Some(tool_calls) = m.get("tool_calls").and_then(Value::as_array) {
            for tc in tool_calls {
                segs.extend(Self::tool_call_segments(tc, true)?);
            }
        }

        Self::sp(segs, IM_END, "asst/role", true);
        Self::sp(segs, "\n", "asst/role", false);
        Ok(())
    }

    fn tool_call_segments(tc: &Value, trainable: bool) -> Result<Vec<EncodeSegment>> {
        let (name, arguments) = Self::tc_fields(tc);
        let pairs = Self::normalize_arguments(arguments)?;
        let mut body = String::new();
        body.push_str("<function=");
        body.push_str(name);
        body.push_str(">\n");
        for (k, v) in pairs {
            body.push_str("<parameter=");
            body.push_str(&k);
            body.push_str(">\n");
            body.push_str(&Self::as_text(&v));
            body.push_str("\n</parameter>\n");
        }
        body.push_str("</function>\n");

        Ok(vec![
            EncodeSegment {
                text: format!("{TOOL_CALL_O}\n"),
                allow_special: true,
                trainable,
                tag: "tc/open",
            },
            EncodeSegment {
                text: body,
                allow_special: false,
                trainable,
                tag: "tc/body",
            },
            EncodeSegment {
                text: TOOL_CALL_C.to_string(),
                allow_special: true,
                trainable,
                tag: "tc/close",
            },
        ])
    }

    fn tc_fields(tc: &Value) -> (&str, Option<&Value>) {
        if let Some(fn_obj) = tc.get("function").and_then(Value::as_object) {
            let name = fn_obj.get("name").and_then(Value::as_str).unwrap_or("");
            let args = fn_obj.get("arguments");
            (name, args)
        } else {
            let name = tc.get("name").and_then(Value::as_str).unwrap_or("");
            let args = tc.get("arguments");
            (name, args)
        }
    }

    fn normalize_arguments(arguments: Option<&Value>) -> Result<Vec<(String, Value)>> {
        let Some(arg_val) = arguments else {
            return Ok(Vec::new());
        };
        if arg_val.is_null() {
            return Ok(Vec::new());
        }
        let owned: Value;
        let resolved = if let Some(s) = arg_val.as_str() {
            let trimmed = s.trim();
            if trimmed.is_empty() {
                return Ok(Vec::new());
            }
            owned = serde_json::from_str(trimmed)
                .with_context(|| format!("tool arguments not valid JSON: {s:?}"))?;
            &owned
        } else {
            arg_val
        };

        if let Some(obj) = resolved.as_object() {
            return Ok(obj.iter().map(|(k, v)| (k.clone(), v.clone())).collect());
        }
        if let Some(arr) = resolved.as_array() {
            let mut pairs = Vec::new();
            for item in arr {
                let obj = item
                    .as_object()
                    .ok_or_else(|| anyhow::anyhow!("list argument element must be dict"))?;
                for (k, v) in obj {
                    pairs.push((k.clone(), v.clone()));
                }
            }
            return Ok(pairs);
        }
        bail!("unsupported tool arguments type: {resolved:?}")
    }

    fn tool_call_id_index(tool_calls: Option<&Value>) -> HashMap<String, (usize, Option<String>)> {
        let mut index = HashMap::new();
        let Some(arr) = tool_calls.and_then(Value::as_array) else {
            return index;
        };
        for (i, tc) in arr.iter().enumerate() {
            let pos = i + 1;
            let Some(obj) = tc.as_object() else {
                continue;
            };
            let Some(cid) = obj.get("id").filter(|v| !v.is_null()) else {
                continue;
            };
            let key = match cid {
                Value::String(s) => s.clone(),
                other => other.to_string(),
            };
            if index.contains_key(&key) {
                continue;
            }
            let name = obj
                .get("function")
                .and_then(Value::as_object)
                .and_then(|f| f.get("name"))
                .or_else(|| obj.get("name"))
                .and_then(Value::as_str)
                .map(ToString::to_string);
            index.insert(key, (pos, name));
        }
        index
    }

    fn reorder_tool_results(messages: Vec<Value>) -> Vec<Value> {
        let mut out = Vec::with_capacity(messages.len());
        let mut id_index: HashMap<String, (usize, Option<String>)> = HashMap::new();
        let mut i = 0;
        let n = messages.len();
        while i < n {
            let role = messages[i]
                .get("role")
                .and_then(Value::as_str)
                .unwrap_or("");
            if role == "assistant" {
                id_index = Self::tool_call_id_index(messages[i].get("tool_calls"));
                out.push(messages[i].clone());
                i += 1;
                continue;
            }
            if role != "tool" {
                out.push(messages[i].clone());
                i += 1;
                continue;
            }

            let mut run: Vec<(Option<usize>, usize, Value, Option<String>)> = Vec::new();
            let mut off = 0usize;
            let mut unresolved = false;
            while i < n
                && messages[i].get("role").and_then(Value::as_str) == Some("tool")
            {
                let tm = messages[i].clone();
                let cid_val = tm.get("tool_call_id").or_else(|| tm.get("id"));
                let matched = cid_val
                    .filter(|v| !v.is_null())
                    .and_then(|v| {
                        let k = match v {
                            Value::String(s) => s.clone(),
                            other => other.to_string(),
                        };
                        id_index.get(&k)
                    });
                if let Some((pos, name)) = matched {
                    run.push((Some(*pos), off, tm, name.clone()));
                } else {
                    unresolved = true;
                    run.push((None, off, tm, None));
                }
                off += 1;
                i += 1;
            }

            if unresolved {
                for (_, _, tm, _) in run {
                    out.push(tm);
                }
            } else {
                run.sort_by_key(|(pos, off, _, _)| (pos.unwrap_or(usize::MAX), *off));
                for (_, _, mut tm, name) in run {
                    if let (Some(obj), Some(n)) = (tm.as_object_mut(), name) {
                        obj.insert("tool".to_string(), Value::String(n.clone()));
                        if obj.contains_key("name") {
                            obj.insert("name".to_string(), Value::String(n));
                        }
                    }
                    out.push(tm);
                }
            }
        }
        out
    }

    fn reasoning_to_text(reasoning: Option<&Value>) -> String {
        let Some(r) = reasoning else {
            return String::new();
        };
        if r.is_null() {
            return String::new();
        }
        if let Some(s) = r.as_str() {
            return s.to_string();
        }
        if let Some(arr) = r.as_array() {
            let mut out = String::new();
            for part in arr {
                if let Some(s) = part.as_str() {
                    out.push_str(s);
                } else if let Some(obj) = part.as_object() {
                    let ptype = obj.get("type").and_then(Value::as_str);
                    if ptype.is_none() || ptype == Some("text") {
                        if let Some(t) = obj.get("text").and_then(Value::as_str) {
                            out.push_str(t);
                        }
                    } else {
                        out.push_str(&Self::as_text(part));
                    }
                } else {
                    out.push_str(&Self::as_text(part));
                }
            }
            return out;
        }
        Self::as_text(r)
    }

    fn render_tools_block(segs: &mut Vec<EncodeSegment>, tools_norm: &[Value]) {
        Self::sp(
            segs,
            "# Tools\n\n\
You may call one or more functions to assist with the user query.\n\n\
You are provided with function signatures within <tools></tools> XML tags:\n\
<tools>\n",
            "tools/prose",
            false,
        );
        for t in tools_norm {
            Self::dt(segs, python_json_dumps(t), "tools/schema", false);
            Self::sp(segs, "\n", "tools/sep", false);
        }
        Self::sp(
            segs,
            "</tools>\n\nIf you choose to call a function, use exactly this format:\n",
            "tools/prose2",
            false,
        );
        Self::sp(segs, format!("{TOOL_CALL_O}\n"), "tools/ex", false);
        Self::dt(
            segs,
            "<function={function-name}>\n\
<parameter={parameter-name}>\n\
{parameter-value}\n\
</parameter>\n\
</function>\n",
            "tools/ex",
            false,
        );
        Self::sp(segs, TOOL_CALL_C, "tools/ex", false);
    }

    fn normalize_tools(tools: Option<&[Value]>) -> Result<Vec<Value>> {
        let Some(tools) = tools else {
            return Ok(Vec::new());
        };
        if tools.is_empty() {
            return Ok(Vec::new());
        }
        let mut out = Vec::with_capacity(tools.len());
        for t in tools {
            let obj = t
                .as_object()
                .ok_or_else(|| anyhow::anyhow!("unsupported tool spec: must be JSON object"))?;
            if obj.get("type").and_then(Value::as_str) == Some("function")
                && obj.contains_key("function")
            {
                out.push(t.clone());
            } else if let Some(f) = obj.get("function") {
                let mut m = Map::new();
                m.insert("type".to_string(), Value::String("function".to_string()));
                m.insert("function".to_string(), f.clone());
                out.push(Value::Object(m));
            } else {
                let mut m = Map::new();
                m.insert("type".to_string(), Value::String("function".to_string()));
                m.insert("function".to_string(), t.clone());
                out.push(Value::Object(m));
            }
        }
        Ok(out)
    }

    fn render_content(
        segs: &mut Vec<EncodeSegment>,
        content: Option<&Value>,
        tag: &'static str,
        trainable: bool,
    ) -> Result<()> {
        let Some(content) = content else {
            return Ok(());
        };
        if content.is_null() {
            return Ok(());
        }
        if let Some(s) = content.as_str() {
            Self::dt(segs, s, tag, trainable);
            return Ok(());
        }
        if let Some(arr) = content.as_array() {
            for part in arr {
                if let Some(s) = part.as_str() {
                    Self::dt(segs, s, tag, trainable);
                    continue;
                }
                let ptype = part.get("type").and_then(Value::as_str);
                match ptype {
                    Some("text") => {
                        let text = part.get("text").and_then(Value::as_str).unwrap_or("");
                        Self::dt(segs, text, tag, trainable);
                    }
                    Some("image") | Some("image_url") => {
                        Self::sp(
                            segs,
                            format!("{VISION_START}{IMAGE_PAD}{VISION_END}"),
                            "content/image",
                            false,
                        );
                    }
                    Some("video") | Some("video_url") => {
                        Self::sp(
                            segs,
                            format!("{VISION_START}{VIDEO_PAD}{VISION_END}"),
                            "content/video",
                            false,
                        );
                    }
                    Some("audio") | Some("audio_url") => {
                        Self::sp(
                            segs,
                            format!("{AUDIO_START}{AUDIO_PAD}{AUDIO_END}"),
                            "content/audio",
                            false,
                        );
                    }
                    other => bail!("unsupported content part type: {other:?}"),
                }
            }
            return Ok(());
        }
        Self::dt(segs, Self::as_text(content), tag, trainable);
        Ok(())
    }

    fn as_text(v: &Value) -> String {
        if let Some(s) = v.as_str() {
            s.to_string()
        } else {
            python_json_dumps(v)
        }
    }
}

/// Deterministic serializer matching Python's `json.dumps(val, ensure_ascii=False)`
/// (uses `", "` and `": "` separators and preserves JSON object key insertion order).
pub fn python_json_dumps(val: &Value) -> String {
    let mut out = String::new();
    write_python_json(val, &mut out);
    out
}

fn write_python_json(val: &Value, out: &mut String) {
    match val {
        Value::Null => out.push_str("null"),
        Value::Bool(true) => out.push_str("true"),
        Value::Bool(false) => out.push_str("false"),
        Value::Number(n) => {
            if let Some(i) = n.as_i64() {
                out.push_str(&i.to_string());
            } else if let Some(u) = n.as_u64() {
                out.push_str(&u.to_string());
            } else if let Some(f) = n.as_f64() {
                // Match Python float formatting (e.g., 0.0 stays "0.0")
                let s = f.to_string();
                if !s.contains('.') && !s.contains('e') && !s.contains('E') {
                    out.push_str(&s);
                    out.push_str(".0");
                } else {
                    out.push_str(&s);
                }
            } else {
                out.push_str(&n.to_string());
            }
        }
        Value::String(s) => {
            out.push('"');
            for ch in s.chars() {
                match ch {
                    '"' => out.push_str("\\\""),
                    '\\' => out.push_str("\\\\"),
                    '\x08' => out.push_str("\\b"),
                    '\x0c' => out.push_str("\\f"),
                    '\n' => out.push_str("\\n"),
                    '\r' => out.push_str("\\r"),
                    '\t' => out.push_str("\\t"),
                    c if (c as u32) < 0x20 => {
                        out.push_str(&format!("\\u{:04x}", c as u32));
                    }
                    c => out.push(c),
                }
            }
            out.push('"');
        }
        Value::Array(arr) => {
            out.push('[');
            for (i, item) in arr.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                write_python_json(item, out);
            }
            out.push(']');
        }
        Value::Object(map) => {
            out.push('{');
            for (i, (k, v)) in map.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                write_python_json(&Value::String(k.clone()), out);
                out.push_str(": ");
                write_python_json(v, out);
            }
            out.push('}');
        }
    }
}

/// Sort tools strictly by `function.name` ascending to keep the KV/Mamba prefix immutable.
pub fn sort_tools_deterministically(mut tools: Vec<Value>) -> Vec<Value> {
    tools.sort_by(|a, b| {
        let na = a
            .get("function")
            .and_then(|f| f.get("name"))
            .and_then(Value::as_str)
            .unwrap_or("");
        let nb = b
            .get("function")
            .and_then(|f| f.get("name"))
            .and_then(Value::as_str)
            .unwrap_or("");
        na.cmp(nb)
    });
    tools
}

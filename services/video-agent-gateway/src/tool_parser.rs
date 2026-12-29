//! Pure-Rust three-syntax safe tool-call parser and ToolSchema validator.
//!
//! Supported syntaxes (in priority order, Design Section 4.3):
//! 1. `<tool_call>{"name": "...", "arguments": {...}}</tool_call>` (JSON via `serde_json`)
//! 2. `<function=name><parameter=k>v</parameter></function>` (non-backtracking state machine)
//! 3. Pythonic `tool_name(k=v, ...)` (recursive-descent literal-only parser: strings, numbers,
//!    booleans, None, lists, dicts — zero code execution)

use std::collections::{HashMap, HashSet};

use serde::{Deserialize, Serialize};
use serde_json::{Map, Number, Value};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ToolSyntax {
    JsonTag,
    XmlFunction,
    Pythonic,
}

impl ToolSyntax {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::JsonTag => "json_tag",
            Self::XmlFunction => "xml_function",
            Self::Pythonic => "pythonic",
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct ParsedToolCall {
    pub name: String,
    pub arguments: Value,
    pub syntax: ToolSyntax,
}

#[derive(Debug, Clone)]
pub struct ToolSchema {
    pub name: String,
    pub required: Vec<String>,
    pub param_order: Vec<String>,
    pub properties: HashSet<String>,
    pub raw: Value,
}

#[derive(Debug, Clone)]
pub struct ToolRegistry {
    schemas: HashMap<String, ToolSchema>,
}

impl ToolRegistry {
    pub fn from_tool_values(tools: &[Value]) -> Self {
        let mut schemas = HashMap::new();
        for t in tools {
            let fn_obj = t.get("function").unwrap_or(t);
            let Some(name) = fn_obj.get("name").and_then(Value::as_str) else {
                continue;
            };
            let params = fn_obj.get("parameters");
            let required: Vec<String> = params
                .and_then(|p| p.get("required"))
                .and_then(Value::as_array)
                .map(|arr| {
                    arr.iter()
                        .filter_map(|v| v.as_str().map(ToString::to_string))
                        .collect()
                })
                .unwrap_or_default();
            let mut param_order = required.clone();
            let mut properties = HashSet::new();
            if let Some(prop_map) = params.and_then(|p| p.get("properties")).and_then(Value::as_object) {
                for k in prop_map.keys() {
                    properties.insert(k.clone());
                    if !param_order.contains(k) {
                        param_order.push(k.clone());
                    }
                }
            }
            schemas.insert(
                name.to_string(),
                ToolSchema {
                    name: name.to_string(),
                    required,
                    param_order,
                    properties,
                    raw: t.clone(),
                },
            );
        }
        Self { schemas }
    }

    pub fn contains(&self, name: &str) -> bool {
        self.schemas.contains_key(name)
    }

    pub fn get(&self, name: &str) -> Option<&ToolSchema> {
        self.schemas.get(name)
    }

    pub fn len(&self) -> usize {
        self.schemas.len()
    }

    pub fn is_empty(&self) -> bool {
        self.schemas.is_empty()
    }

    pub fn validate(&self, call: &ParsedToolCall) -> Result<(), ToolParseError> {
        let schema = self
            .schemas
            .get(&call.name)
            .ok_or_else(|| ToolParseError::UnknownTool(call.name.clone()))?;
        let args_obj = call
            .arguments
            .as_object()
            .ok_or_else(|| ToolParseError::ArgumentsNotObject(call.name.clone()))?;
        for req in &schema.required {
            if !args_obj.contains_key(req) || args_obj.get(req).is_some_and(Value::is_null) {
                return Err(ToolParseError::MissingRequiredParam {
                    tool: call.name.clone(),
                    param: req.clone(),
                });
            }
        }
        Ok(())
    }
}

#[derive(Debug, thiserror::Error, PartialEq, Eq)]
pub enum ToolParseError {
    #[error("no valid tool call found in model output")]
    NoToolCallFound,
    #[error("unknown tool name: {0}")]
    UnknownTool(String),
    #[error("tool '{0}' arguments must be a JSON object")]
    ArgumentsNotObject(String),
    #[error("tool '{tool}' missing required parameter '{param}'")]
    MissingRequiredParam { tool: String, param: String },
    #[error("malformed tool call: {0}")]
    Malformed(String),
}

/// Strip `<think>...</think>` prefix if present before parsing tool calls.
pub fn strip_think_block(raw: &str) -> &str {
    let trimmed = raw.trim();
    if let Some(end_idx) = trimmed.find("</think>") {
        return trimmed[end_idx + "</think>".len()..].trim();
    }
    trimmed
}

/// Parse a raw Qwen4 assistant generation using the 3-syntax unified parser and validate against registry.
pub fn parse_and_validate_tool_call(
    raw_output: &str,
    registry: &ToolRegistry,
) -> Result<ParsedToolCall, ToolParseError> {
    let text = strip_think_block(raw_output);
    let parsed = parse_tool_call_unchecked(text, Some(registry))?;
    registry.validate(&parsed)?;
    Ok(parsed)
}

/// Parse a tool call in priority order: (1) `<tool_call>{JSON}</tool_call>`, (2) `<function=...>` XML, (3) Pythonic.
pub fn parse_tool_call_unchecked(
    text: &str,
    registry: Option<&ToolRegistry>,
) -> Result<ParsedToolCall, ToolParseError> {
    if let Some(call) = parse_json_tag_syntax(text)? {
        return Ok(call);
    }
    if let Some(call) = parse_xml_function_syntax(text)? {
        return Ok(call);
    }
    if let Some(call) = parse_pythonic_syntax(text, registry)? {
        return Ok(call);
    }
    Err(ToolParseError::NoToolCallFound)
}

/// Syntax 1: `<tool_call>{"name": "...", "arguments": {...}}</tool_call>`
fn parse_json_tag_syntax(text: &str) -> Result<Option<ParsedToolCall>, ToolParseError> {
    let Some(start) = text.find("<tool_call>") else {
        return Ok(None);
    };
    let after_open = &text[start + "<tool_call>".len()..];
    let inner = match after_open.find("</tool_call>") {
        Some(end) => after_open[..end].trim(),
        None => after_open.trim(),
    };
    if !inner.starts_with('{') {
        // Likely `<tool_call>\n<function=...>` which is Syntax 2
        return Ok(None);
    }
    let val: Value = serde_json::from_str(inner)
        .map_err(|e| ToolParseError::Malformed(format!("invalid JSON inside <tool_call>: {e}")))?;
    let obj = val
        .as_object()
        .ok_or_else(|| ToolParseError::Malformed("<tool_call> JSON must be an object".into()))?;
    let name = obj
        .get("name")
        .and_then(Value::as_str)
        .ok_or_else(|| ToolParseError::Malformed("<tool_call> JSON missing 'name'".into()))?
        .to_string();
    let arguments = match obj.get("arguments") {
        Some(Value::String(s)) => serde_json::from_str(s)
            .map_err(|e| ToolParseError::Malformed(format!("invalid JSON string arguments: {e}")))?,
        Some(v) => v.clone(),
        None => Value::Object(Map::new()),
    };
    Ok(Some(ParsedToolCall {
        name,
        arguments,
        syntax: ToolSyntax::JsonTag,
    }))
}

/// Syntax 2: `<function=name><parameter=k>v</parameter></function>` (non-backtracking scanner).
fn parse_xml_function_syntax(text: &str) -> Result<Option<ParsedToolCall>, ToolParseError> {
    let Some(fn_pos) = text.find("<function=") else {
        return Ok(None);
    };
    let rest = &text[fn_pos + "<function=".len()..];
    let Some(gt_pos) = rest.find('>') else {
        return Err(ToolParseError::Malformed(
            "unclosed <function= tag".to_string(),
        ));
    };
    let name = rest[..gt_pos].trim();
    if name.is_empty() || !name.chars().all(|c| c.is_ascii_alphanumeric() || c == '_') {
        return Err(ToolParseError::Malformed(format!(
            "invalid function name in XML tag: '{name}'"
        )));
    }
    let after_header = &rest[gt_pos + 1..];
    let Some(close_fn_pos) = after_header.find("</function>") else {
        return Err(ToolParseError::Malformed(
            "missing </function> closing tag (possibly truncated)".to_string(),
        ));
    };
    let mut body = &after_header[..close_fn_pos];
    let mut params = Map::new();

    while let Some(p_start) = body.find("<parameter=") {
        let p_rest = &body[p_start + "<parameter=".len()..];
        let Some(p_gt) = p_rest.find('>') else {
            return Err(ToolParseError::Malformed(
                "unclosed <parameter= tag".to_string(),
            ));
        };
        let key = p_rest[..p_gt].trim().to_string();
        let val_rest = &p_rest[p_gt + 1..];
        let Some(p_close) = val_rest.find("</parameter>") else {
            return Err(ToolParseError::Malformed(format!(
                "missing </parameter> closing tag for '{key}'"
            )));
        };
        let raw_val = val_rest[..p_close].trim();
        let parsed_val = parse_scalar_or_json(raw_val);
        params.insert(key, parsed_val);
        body = &val_rest[p_close + "</parameter>".len()..];
    }

    Ok(Some(ParsedToolCall {
        name: name.to_string(),
        arguments: Value::Object(params),
        syntax: ToolSyntax::XmlFunction,
    }))
}

fn parse_scalar_or_json(raw: &str) -> Value {
    if raw.is_empty() {
        return Value::String(String::new());
    }
    if let Ok(v) = serde_json::from_str::<Value>(raw) {
        return v;
    }
    // Also accept Python-style literals like `['blue cup']` or `True`/`False`/`None`
    let mut parser = PyLiteralParser::new(raw);
    if let Ok(v) = parser.parse_value() {
        parser.skip_ws();
        if parser.is_eof() {
            return v;
        }
    }
    Value::String(raw.to_string())
}

/// Syntax 3: Pythonic `tool_name(k=v, ...)` — pure-Rust recursive-descent literal parser.
fn parse_pythonic_syntax(
    text: &str,
    registry: Option<&ToolRegistry>,
) -> Result<Option<ParsedToolCall>, ToolParseError> {
    // Strip optional markdown code fences or outer whitespace
    let cleaned = text
        .trim()
        .trim_start_matches("```python")
        .trim_start_matches("```")
        .trim_end_matches("```")
        .trim();

    let bytes = cleaned.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        if is_ident_start(bytes[i]) {
            let start = i;
            i += 1;
            while i < bytes.len() && is_ident_continue(bytes[i]) {
                i += 1;
            }
            let ident = &cleaned[start..i];
            let mut j = i;
            while j < bytes.len() && bytes[j].is_ascii_whitespace() {
                j += 1;
            }
            if j < bytes.len() && bytes[j] == b'(' {
                let candidate_ok = registry.map(|r| r.contains(ident)).unwrap_or(true);
                if candidate_ok {
                    let param_order: &[String] = registry
                        .and_then(|r| r.get(ident))
                        .map(|s| s.param_order.as_slice())
                        .unwrap_or(&[]);
                    let mut parser = PyLiteralParser::new(&cleaned[j..]);
                    match parser.parse_call_args(param_order) {
                        Ok(map) => {
                            return Ok(Some(ParsedToolCall {
                                name: ident.to_string(),
                                arguments: Value::Object(map),
                                syntax: ToolSyntax::Pythonic,
                            }));
                        }
                        Err(e) => {
                            if registry.is_some() {
                                return Err(ToolParseError::Malformed(format!(
                                    "failed to parse Pythonic call '{ident}(...)': {e}"
                                )));
                            }
                        }
                    }
                }
            }
        } else {
            i += 1;
        }
    }
    Ok(None)
}

fn is_ident_start(b: u8) -> bool {
    b.is_ascii_alphabetic() || b == b'_'
}

fn is_ident_continue(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_'
}

struct PyLiteralParser<'a> {
    src: &'a str,
    pos: usize,
}

impl<'a> PyLiteralParser<'a> {
    fn new(src: &'a str) -> Self {
        Self { src, pos: 0 }
    }

    fn is_eof(&self) -> bool {
        self.pos >= self.src.len()
    }

    fn rest(&self) -> &'a str {
        &self.src[self.pos..]
    }

    fn peek(&self) -> Option<char> {
        self.rest().chars().next()
    }

    fn bump(&mut self) -> Option<char> {
        let ch = self.peek()?;
        self.pos += ch.len_utf8();
        Some(ch)
    }

    fn skip_ws(&mut self) {
        while let Some(c) = self.peek() {
            if c.is_whitespace() {
                self.pos += c.len_utf8();
            } else {
                break;
            }
        }
    }

    fn parse_call_args(&mut self, param_order: &[String]) -> Result<Map<String, Value>, String> {
        self.skip_ws();
        if self.bump() != Some('(') {
            return Err("expected '('".to_string());
        }
        let mut map = Map::new();
        let mut positional_idx = 0usize;
        loop {
            self.skip_ws();
            if self.peek() == Some(')') {
                self.bump();
                return Ok(map);
            }

            // Look ahead to check if this is `ident = value` (keyword arg) or a positional literal.
            let saved_pos = self.pos;
            let parsed_kw = if let Ok(key) = self.parse_ident() {
                self.skip_ws();
                if self.peek() == Some('=') {
                    self.bump();
                    self.skip_ws();
                    let val = self.parse_value()?;
                    Some((key, val))
                } else {
                    self.pos = saved_pos;
                    None
                }
            } else {
                self.pos = saved_pos;
                None
            };

            if let Some((key, val)) = parsed_kw {
                map.insert(key, val);
            } else {
                let val = self.parse_value()?;
                let key = param_order
                    .get(positional_idx)
                    .cloned()
                    .unwrap_or_else(|| format!("arg{positional_idx}"));
                positional_idx += 1;
                map.insert(key, val);
            }

            self.skip_ws();
            match self.peek() {
                Some(',') => {
                    self.bump();
                }
                Some(')') => {
                    self.bump();
                    return Ok(map);
                }
                other => return Err(format!("expected ',' or ')' in call, got {other:?}")),
            }
        }
    }

    fn parse_ident(&mut self) -> Result<String, String> {
        self.skip_ws();
        let start = self.pos;
        match self.peek() {
            Some(c) if c.is_ascii_alphabetic() || c == '_' => {
                self.bump();
            }
            other => return Err(format!("expected identifier, got {other:?}")),
        }
        while let Some(c) = self.peek() {
            if c.is_ascii_alphanumeric() || c == '_' {
                self.bump();
            } else {
                break;
            }
        }
        Ok(self.src[start..self.pos].to_string())
    }

    fn parse_value(&mut self) -> Result<Value, String> {
        self.skip_ws();
        match self.peek() {
            Some('"') | Some('\'') => self.parse_string().map(Value::String),
            Some('[') => self.parse_list(),
            Some('{') => self.parse_dict(),
            Some('(') => self.parse_tuple_as_array(),
            Some(c) if c == '-' || c == '+' || c.is_ascii_digit() => self.parse_number(),
            Some(c) if c.is_ascii_alphabetic() => self.parse_keyword(),
            other => Err(format!("unexpected token in Pythonic literal: {other:?}")),
        }
    }

    fn parse_keyword(&mut self) -> Result<Value, String> {
        let ident = self.parse_ident()?;
        match ident.as_str() {
            "True" | "true" => Ok(Value::Bool(true)),
            "False" | "false" => Ok(Value::Bool(false)),
            "None" | "null" => Ok(Value::Null),
            other => Err(format!(
                "disallowed non-literal identifier '{other}' (code execution forbidden)"
            )),
        }
    }

    fn parse_string(&mut self) -> Result<String, String> {
        let quote = self.bump().ok_or_else(|| "expected quote".to_string())?;
        let mut out = String::new();
        while let Some(ch) = self.bump() {
            if ch == quote {
                return Ok(out);
            }
            if ch == '\\' {
                let esc = self
                    .bump()
                    .ok_or_else(|| "unterminated escape in string".to_string())?;
                match esc {
                    'n' => out.push('\n'),
                    'r' => out.push('\r'),
                    't' => out.push('\t'),
                    '\\' => out.push('\\'),
                    '\'' => out.push('\''),
                    '"' => out.push('"'),
                    'u' => {
                        let mut hex = String::with_capacity(4);
                        for _ in 0..4 {
                            hex.push(
                                self.bump()
                                    .ok_or_else(|| "truncated \\u escape".to_string())?,
                            );
                        }
                        let code = u32::from_str_radix(&hex, 16)
                            .map_err(|_| format!("invalid \\u escape: {hex}"))?;
                        let decoded = char::from_u32(code)
                            .ok_or_else(|| format!("invalid unicode scalar: {code}"))?;
                        out.push(decoded);
                    }
                    other => {
                        out.push('\\');
                        out.push(other);
                    }
                }
            } else {
                out.push(ch);
            }
        }
        Err("unterminated string literal".to_string())
    }

    fn parse_number(&mut self) -> Result<Value, String> {
        let start = self.pos;
        if matches!(self.peek(), Some('-') | Some('+')) {
            self.bump();
        }
        let mut is_float = false;
        while let Some(c) = self.peek() {
            if c.is_ascii_digit() {
                self.bump();
            } else if c == '.' || c == 'e' || c == 'E' {
                is_float = true;
                self.bump();
                if matches!(c, 'e' | 'E') && matches!(self.peek(), Some('+') | Some('-')) {
                    self.bump();
                }
            } else {
                break;
            }
        }
        let slice = &self.src[start..self.pos];
        let normalized = slice.strip_prefix('+').unwrap_or(slice);
        if is_float {
            let f: f64 = normalized
                .parse()
                .map_err(|_| format!("invalid float literal: {slice}"))?;
            let n = Number::from_f64(f).ok_or_else(|| format!("non-finite float: {slice}"))?;
            Ok(Value::Number(n))
        } else {
            let i: i64 = normalized
                .parse()
                .map_err(|_| format!("invalid integer literal: {slice}"))?;
            Ok(Value::Number(Number::from(i)))
        }
    }

    fn parse_list(&mut self) -> Result<Value, String> {
        self.bump(); // '['
        let mut items = Vec::new();
        loop {
            self.skip_ws();
            if self.peek() == Some(']') {
                self.bump();
                return Ok(Value::Array(items));
            }
            items.push(self.parse_value()?);
            self.skip_ws();
            match self.peek() {
                Some(',') => {
                    self.bump();
                }
                Some(']') => {
                    self.bump();
                    return Ok(Value::Array(items));
                }
                other => return Err(format!("expected ',' or ']' in list, got {other:?}")),
            }
        }
    }

    fn parse_tuple_as_array(&mut self) -> Result<Value, String> {
        self.bump(); // '('
        let mut items = Vec::new();
        loop {
            self.skip_ws();
            if self.peek() == Some(')') {
                self.bump();
                return Ok(Value::Array(items));
            }
            items.push(self.parse_value()?);
            self.skip_ws();
            match self.peek() {
                Some(',') => {
                    self.bump();
                }
                Some(')') => {
                    self.bump();
                    return Ok(Value::Array(items));
                }
                other => return Err(format!("expected ',' or ')' in tuple, got {other:?}")),
            }
        }
    }

    fn parse_dict(&mut self) -> Result<Value, String> {
        self.bump(); // '{'
        let mut map = Map::new();
        loop {
            self.skip_ws();
            if self.peek() == Some('}') {
                self.bump();
                return Ok(Value::Object(map));
            }
            let key = self.parse_string()?;
            self.skip_ws();
            if self.bump() != Some(':') {
                return Err(format!("expected ':' after dict key '{key}'"));
            }
            let val = self.parse_value()?;
            map.insert(key, val);
            self.skip_ws();
            match self.peek() {
                Some(',') => {
                    self.bump();
                }
                Some('}') => {
                    self.bump();
                    return Ok(Value::Object(map));
                }
                other => return Err(format!("expected ',' or '}}' in dict, got {other:?}")),
            }
        }
    }
}

//! Inference backend abstraction. The model is a replaceable runtime part:
//! two real backends ship with the kernel — any OpenAI-compatible chat
//! service and Google AI Edge's LiteRT-LM runtime — and business code can
//! implement `InferenceBackend` itself (C-ABI wrappers over llama.cpp /
//! vendor NPU runtimes belong there) and inject it via `Kernel::builder`.
//!
//! The input is multimodal: text plus optional images. Backends that cannot
//! carry images must say so loudly instead of silently dropping them.

use crate::context::ContextEntry;
use anyhow::Context as _;
use base64::Engine as _;
use serde::{Deserialize, Serialize};

/// OpenAI-compatible function tool specification advertised to the model.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ToolDef {
    pub name: String,
    #[serde(default)]
    pub description: String,
    /// JSON Schema object describing the tool arguments.
    #[serde(default = "default_tool_parameters")]
    pub parameters: serde_json::Value,
}

fn default_tool_parameters() -> serde_json::Value {
    serde_json::json!({
        "type": "object",
        "properties": {}
    })
}

impl ToolDef {
    pub fn minimal(name: impl Into<String>) -> Self {
        let name = name.into();
        Self {
            description: format!("Invoke the {name} tool."),
            name,
            parameters: default_tool_parameters(),
        }
    }

    pub fn new(
        name: impl Into<String>,
        description: impl Into<String>,
        parameters: serde_json::Value,
    ) -> Self {
        Self {
            name: name.into(),
            description: description.into(),
            parameters,
        }
    }

    /// Render as a standard OpenAI `tools[]` entry.
    pub fn to_openai_json(&self) -> serde_json::Value {
        serde_json::json!({
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            }
        })
    }
}

/// One parsed native function call from the model.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ToolCall {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub id: Option<String>,
    pub name: String,
    #[serde(default)]
    pub arguments: serde_json::Value,
}

/// Result of a single model inference step.
#[derive(Debug, Clone, PartialEq)]
pub enum ModelOutput {
    /// Native OpenAI function calling tool call(s). The kernel executes the
    /// first call to preserve the one-tool-per-step invariant.
    ToolCalls(Vec<ToolCall>),
    /// Direct natural-language reply from a native function-calling model.
    Reply(String),
    /// Raw text command (`{"reply":...}` or `{"tool":...,"args":...}`) checked
    /// strictly by the kernel's JSON command parser.
    Text(String),
}

/// The model rejected the request because it exceeds its context window.
#[derive(Debug)]
pub struct ContextWindowExceeded(pub String);

impl std::fmt::Display for ContextWindowExceeded {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for ContextWindowExceeded {}

/// One image attached to a user turn: raw bytes + mime type. How it reaches
/// the model is the backend's business (data URL, temp file, tensor...).
#[derive(Debug, Clone)]
pub struct ImagePart {
    /// e.g. "image/jpeg", "image/png".
    pub mime: String,
    pub data: Vec<u8>,
}

/// A user turn: text plus optional images.
#[derive(Debug, Clone, Default)]
pub struct UserInput {
    pub text: String,
    pub images: Vec<ImagePart>,
}

impl UserInput {
    pub fn text(t: impl Into<String>) -> Self {
        Self {
            text: t.into(),
            images: vec![],
        }
    }
}

pub trait InferenceBackend: Send {
    /// Whether this turn may open a new session after a context-window error.
    fn supports_context_recovery(&self, _input: &UserInput) -> bool {
        false
    }

    fn generate(
        &mut self,
        system: &str,
        context: &[ContextEntry],
        input: &UserInput,
    ) -> anyhow::Result<String>;

    /// Native OpenAI function-calling entry point.
    /// Defaults to `generate` for backwards compatibility with legacy backends.
    fn generate_with_tools(
        &mut self,
        system: &str,
        context: &[ContextEntry],
        input: &UserInput,
        _tools: &[ToolDef],
    ) -> anyhow::Result<ModelOutput> {
        self.generate(system, context, input).map(ModelOutput::Text)
    }
}

/// Deterministic backend for running the kernel with no model installed:
/// always answers with a plain reply command. Keeps the loop testable.
pub struct MockBackend;

impl InferenceBackend for MockBackend {
    fn generate(
        &mut self,
        _system: &str,
        _context: &[ContextEntry],
        input: &UserInput,
    ) -> anyhow::Result<String> {
        let mut text = format!("[mock] {}", input.text);
        if !input.images.is_empty() {
            text.push_str(&format!(" [+{} image(s)]", input.images.len()));
        }
        Ok(serde_json::json!({ "reply": text }).to_string())
    }
}

/// Any local/LAN service speaking the OpenAI chat-completions protocol
/// (llama.cpp server, ollama, vllm, vendor runtimes...). Images travel as
/// standard `image_url` content parts with base64 data URLs.
pub struct OpenAiBackend {
    pub url: String,
    pub model: String,
    pub api_key: Option<String>,
}

/// Message building is separated from transport so the multimodal shape is
/// unit-testable without a live server.
pub fn build_openai_messages(
    system: &str,
    context: &[ContextEntry],
    input: &UserInput,
) -> Vec<serde_json::Value> {
    let mut messages = vec![serde_json::json!({"role": "system", "content": system})];
    for e in context {
        messages.push(serde_json::json!({"role": e.role, "content": e.content}));
    }
    let content = if input.images.is_empty() {
        // Plain string keeps compatibility with servers that reject arrays.
        serde_json::json!(input.text)
    } else {
        let mut parts = vec![serde_json::json!({"type": "text", "text": input.text})];
        for img in &input.images {
            let b64 = base64::engine::general_purpose::STANDARD.encode(&img.data);
            parts.push(serde_json::json!({
                "type": "image_url",
                "image_url": { "url": format!("data:{};base64,{b64}", img.mime) },
            }));
        }
        serde_json::json!(parts)
    };
    messages.push(serde_json::json!({"role": "user", "content": content}));
    messages
}

/// Build a standard OpenAI chat-completions request body.
/// Only attaches `tools` when non-empty so plain chat / summary requests stay unchanged.
pub fn build_openai_request(
    model: &str,
    messages: &[serde_json::Value],
    temperature: f32,
    tools: &[ToolDef],
) -> serde_json::Value {
    let mut body = serde_json::json!({
        "model": model,
        "messages": messages,
        "temperature": temperature,
    });
    if !tools.is_empty() {
        let tool_defs: Vec<serde_json::Value> = tools.iter().map(ToolDef::to_openai_json).collect();
        body["tools"] = serde_json::Value::Array(tool_defs);
    }
    body
}

/// Parse a standard OpenAI chat-completions JSON response into `ModelOutput`.
/// Prefers native `choices[0].message.tool_calls` when present and non-empty;
/// falls back to `choices[0].message.content`.
pub fn parse_openai_response(resp: &serde_json::Value) -> anyhow::Result<ModelOutput> {
    let message = &resp["choices"][0]["message"];
    if let Some(calls) = message.get("tool_calls").and_then(|v| v.as_array()) {
        if !calls.is_empty() {
            let mut parsed = Vec::with_capacity(calls.len());
            for call in calls {
                let id = call.get("id").and_then(|v| v.as_str()).map(str::to_string);
                let func = call
                    .get("function")
                    .context("tool_call missing function field")?;
                let name = func
                    .get("name")
                    .and_then(|v| v.as_str())
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .context("tool_call missing function.name")?
                    .to_string();
                let arguments = match func.get("arguments") {
                    None | Some(serde_json::Value::Null) => serde_json::json!({}),
                    Some(serde_json::Value::String(s)) => {
                        let trimmed = s.trim();
                        if trimmed.is_empty() {
                            serde_json::json!({})
                        } else {
                            serde_json::from_str::<serde_json::Value>(trimmed)
                                .with_context(|| format!("invalid JSON in tool_call '{name}' arguments"))?
                        }
                    }
                    Some(other) => other.clone(),
                };
                parsed.push(ToolCall {
                    id,
                    name,
                    arguments,
                });
            }
            return Ok(ModelOutput::ToolCalls(parsed));
        }
    }

    let content = extract_message_content(message)
        .context("inference response missing choices[0].message.content and tool_calls")?;
    let trimmed = content.trim();
    if trimmed.starts_with('{') || trimmed.starts_with("```") {
        // Keep legacy JSON protocol / broken JSON going through kernel validation.
        Ok(ModelOutput::Text(content))
    } else {
        Ok(ModelOutput::Reply(content))
    }
}

fn extract_message_content(message: &serde_json::Value) -> Option<String> {
    let content = message.get("content")?;
    if let Some(s) = content.as_str() {
        return Some(s.to_string());
    }
    let arr = content.as_array()?;
    let joined: String = arr
        .iter()
        .filter_map(|p| p["text"].as_str())
        .collect::<Vec<_>>()
        .join("");
    Some(joined)
}

impl InferenceBackend for OpenAiBackend {
    fn generate(
        &mut self,
        system: &str,
        context: &[ContextEntry],
        input: &UserInput,
    ) -> anyhow::Result<String> {
        let messages = build_openai_messages(system, context, input);
        let body = build_openai_request(&self.model, &messages, 0.2, &[]);
        let mut req = ureq::post(&self.url).timeout(std::time::Duration::from_secs(120));
        if let Some(key) = &self.api_key {
            req = req.set("Authorization", &format!("Bearer {key}"));
        }
        let resp: serde_json::Value = req
            .send_json(body)
            .context("inference request failed")?
            .into_json()
            .context("inference response is not JSON")?;
        let content = extract_message_content(&resp["choices"][0]["message"])
            .context("inference response missing choices[0].message.content")?;
        Ok(content)
    }

    fn generate_with_tools(
        &mut self,
        system: &str,
        context: &[ContextEntry],
        input: &UserInput,
        tools: &[ToolDef],
    ) -> anyhow::Result<ModelOutput> {
        let messages = build_openai_messages(system, context, input);
        let body = build_openai_request(&self.model, &messages, 0.2, tools);
        let mut req = ureq::post(&self.url).timeout(std::time::Duration::from_secs(120));
        if let Some(key) = &self.api_key {
            req = req.set("Authorization", &format!("Bearer {key}"));
        }
        let resp: serde_json::Value = req
            .send_json(body)
            .context("inference request failed")?
            .into_json()
            .context("inference response is not JSON")?;
        parse_openai_response(&resp)
    }
}

/// On-device inference through Google AI Edge's LiteRT-LM runtime, driven as
/// a subprocess of the `litert_lm_main` CLI (or any flag-compatible wrapper).
/// One-shot per request: system + bounded context + input are flattened into
/// a single prompt. A tighter in-process FFI binding can replace this behind
/// the same `InferenceBackend` trait without touching the kernel.
pub struct LitertLmBackend {
    /// Path to the litert_lm_main executable.
    pub binary: String,
    /// Path to the .litertlm / .task model bundle.
    pub model_path: String,
    /// Maps to litert_lm_main's `--backend` flag: "cpu" | "gpu" | "npu".
    pub accelerator: Option<String>,
    /// Flag used to pass image files (e.g. "--image_path"). Images are
    /// rejected with a clear error when this is unset, never dropped.
    pub image_arg: Option<String>,
    /// Extra flags appended verbatim.
    pub extra_args: Vec<String>,
}

fn mime_extension(mime: &str) -> &'static str {
    match mime {
        "image/jpeg" | "image/jpg" => "jpg",
        "image/png" => "png",
        "image/webp" => "webp",
        "image/bmp" => "bmp",
        _ => "bin",
    }
}

impl InferenceBackend for LitertLmBackend {
    fn generate(
        &mut self,
        system: &str,
        context: &[ContextEntry],
        input: &UserInput,
    ) -> anyhow::Result<String> {
        let mut prompt = String::new();
        if !system.is_empty() {
            prompt.push_str(system);
            prompt.push_str("\n\n");
        }
        for e in context {
            prompt.push_str(&format!("{}: {}\n", e.role, e.content));
        }
        prompt.push_str(&input.text);

        let mut cmd = std::process::Command::new(&self.binary);
        cmd.arg(format!("--model_path={}", self.model_path));
        if let Some(acc) = &self.accelerator {
            cmd.arg(format!("--backend={acc}"));
        }
        for a in &self.extra_args {
            cmd.arg(a);
        }

        // Images cross via temp files; the CLI only takes paths.
        let mut tmp_files: Vec<std::path::PathBuf> = vec![];
        if !input.images.is_empty() {
            let Some(flag) = &self.image_arg else {
                anyhow::bail!(
                    "litert_lm backend received {} image(s) but no image_arg is configured; \
                     set backend.image_arg (e.g. \"--image_path\") to a flag your \
                     litert_lm build supports",
                    input.images.len()
                );
            };
            let nonce = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or_default();
            for (i, img) in input.images.iter().enumerate() {
                let path = std::env::temp_dir().join(format!(
                    "ea-litert-{}-{nonce}-{i}.{}",
                    std::process::id(),
                    mime_extension(&img.mime)
                ));
                std::fs::write(&path, &img.data)
                    .with_context(|| format!("cannot write temp image {}", path.display()))?;
                cmd.arg(format!("{flag}={}", path.display()));
                tmp_files.push(path);
            }
        }
        cmd.arg(format!("--input_prompt={prompt}"));

        let out = cmd
            .output()
            .with_context(|| format!("cannot run litert_lm binary '{}'", self.binary));
        for f in &tmp_files {
            let _ = std::fs::remove_file(f);
        }
        let out = out?;
        anyhow::ensure!(
            out.status.success(),
            "litert_lm exited with {}: {}",
            out.status,
            String::from_utf8_lossy(&out.stderr).trim()
        );
        Ok(String::from_utf8_lossy(&out.stdout).trim().to_string())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mock_backend_generate() {
        let mut backend = MockBackend;
        let res = backend
            .generate("system prompt", &[], &UserInput::text("hello world"))
            .unwrap();
        let val: serde_json::Value = serde_json::from_str(&res).unwrap();
        assert_eq!(val["reply"], "[mock] hello world");
    }

    #[test]
    fn mock_backend_reports_images() {
        let mut backend = MockBackend;
        let input = UserInput {
            text: "what is this".into(),
            images: vec![ImagePart {
                mime: "image/png".into(),
                data: vec![1, 2, 3],
            }],
        };
        let res = backend.generate("s", &[], &input).unwrap();
        let val: serde_json::Value = serde_json::from_str(&res).unwrap();
        assert_eq!(val["reply"], "[mock] what is this [+1 image(s)]");
    }

    #[test]
    fn openai_messages_text_only_stays_string() {
        let ctx = vec![ContextEntry {
            label: "anonymous".into(),
            role: "user".into(),
            content: "earlier".into(),
        }];
        let msgs = build_openai_messages("sys", &ctx, &UserInput::text("now"));
        assert_eq!(msgs.len(), 3);
        assert_eq!(msgs[0]["role"], "system");
        assert_eq!(msgs[1]["content"], "earlier");
        // No images => plain string content, not an array.
        assert!(msgs[2]["content"].is_string());
        assert_eq!(msgs[2]["content"], "now");
    }

    #[test]
    fn openai_messages_multimodal_content_parts() {
        let input = UserInput {
            text: "describe".into(),
            images: vec![ImagePart {
                mime: "image/jpeg".into(),
                data: b"fakejpg".to_vec(),
            }],
        };
        let msgs = build_openai_messages("sys", &[], &input);
        let content = &msgs[1]["content"];
        assert!(content.is_array());
        assert_eq!(content[0]["type"], "text");
        assert_eq!(content[0]["text"], "describe");
        assert_eq!(content[1]["type"], "image_url");
        let url = content[1]["image_url"]["url"].as_str().unwrap();
        assert!(url.starts_with("data:image/jpeg;base64,"));
        let b64 = url.trim_start_matches("data:image/jpeg;base64,");
        assert_eq!(
            base64::engine::general_purpose::STANDARD
                .decode(b64)
                .unwrap(),
            b"fakejpg"
        );
    }

    #[cfg(unix)]
    fn fake_cli(dir: &std::path::Path, script_body: &str) -> String {
        use std::os::unix::fs::PermissionsExt;
        let path = dir.join("fake_litert_lm.sh");
        std::fs::write(&path, format!("#!/bin/sh\n{script_body}\n")).unwrap();
        std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o755)).unwrap();
        path.to_string_lossy().to_string()
    }

    #[cfg(unix)]
    #[test]
    fn litert_backend_invokes_cli_with_prompt() {
        let dir = std::env::temp_dir().join(format!("ea-litert-test-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        // Echo every argument on its own line so the test can inspect them.
        let bin = fake_cli(&dir, r#"for a in "$@"; do echo "$a"; done"#);
        let mut backend = LitertLmBackend {
            binary: bin,
            model_path: "/models/gemma.litertlm".into(),
            accelerator: Some("cpu".into()),
            image_arg: None,
            extra_args: vec!["--max_tokens=64".into()],
        };
        let out = backend
            .generate("be brief", &[], &UserInput::text("hello"))
            .unwrap();
        assert!(out.contains("--model_path=/models/gemma.litertlm"));
        assert!(out.contains("--backend=cpu"));
        assert!(out.contains("--max_tokens=64"));
        assert!(out.contains("be brief"));
        assert!(out.contains("hello"));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[cfg(unix)]
    #[test]
    fn litert_backend_rejects_images_without_image_arg() {
        let mut backend = LitertLmBackend {
            binary: "/nonexistent".into(),
            model_path: "m".into(),
            accelerator: None,
            image_arg: None,
            extra_args: vec![],
        };
        let input = UserInput {
            text: "x".into(),
            images: vec![ImagePart {
                mime: "image/png".into(),
                data: vec![0],
            }],
        };
        let err = backend.generate("", &[], &input).unwrap_err();
        assert!(err.to_string().contains("image_arg"));
    }

    #[cfg(unix)]
    #[test]
    fn litert_backend_passes_images_as_temp_files() {
        let dir = std::env::temp_dir().join(format!("ea-litert-img-test-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let bin = fake_cli(&dir, r#"for a in "$@"; do echo "$a"; done"#);
        let mut backend = LitertLmBackend {
            binary: bin,
            model_path: "m".into(),
            accelerator: None,
            image_arg: Some("--image_path".into()),
            extra_args: vec![],
        };
        let input = UserInput {
            text: "look".into(),
            images: vec![ImagePart {
                mime: "image/jpeg".into(),
                data: vec![0xff, 0xd8],
            }],
        };
        let out = backend.generate("", &[], &input).unwrap();
        let img_line = out
            .lines()
            .find(|l| l.starts_with("--image_path="))
            .expect("image flag passed to CLI");
        assert!(img_line.ends_with(".jpg"));
        // Temp file is cleaned up after the call.
        let path = img_line.trim_start_matches("--image_path=");
        assert!(!std::path::Path::new(path).exists());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn openai_request_attaches_tools_only_when_non_empty() {
        let msgs = build_openai_messages("sys", &[], &UserInput::text("hi"));
        let plain = build_openai_request("m", &msgs, 0.2, &[]);
        assert!(plain.get("tools").is_none());

        let tool = ToolDef::new(
            "remember_knowledge",
            "Save a long-term user preference.",
            serde_json::json!({
                "type": "object",
                "properties": {
                    "predicate": {"type": "string"},
                    "value": {}
                },
                "required": ["predicate", "value"]
            }),
        );
        let with_tools = build_openai_request("m", &msgs, 0.2, &[tool]);
        let tools = with_tools["tools"].as_array().unwrap();
        assert_eq!(tools.len(), 1);
        assert_eq!(tools[0]["type"], "function");
        assert_eq!(tools[0]["function"]["name"], "remember_knowledge");
        assert_eq!(
            tools[0]["function"]["parameters"]["required"],
            serde_json::json!(["predicate", "value"])
        );
    }

    #[test]
    fn parse_openai_response_handles_native_tool_calls_plain_reply_and_legacy_json() {
        let fc_resp = serde_json::json!({
            "choices": [{
                "finish_reason": "tool_calls",
                "message": {
                    "role": "assistant",
                    "content": null,
                    "tool_calls": [{
                        "id": "call_1",
                        "type": "function",
                        "function": {
                            "name": "set_desired",
                            "arguments": "{\"entity\":\"device.lamp_1\",\"field\":\"power\",\"value\":true}"
                        }
                    }]
                }
            }]
        });
        match parse_openai_response(&fc_resp).unwrap() {
            ModelOutput::ToolCalls(calls) => {
                assert_eq!(calls.len(), 1);
                assert_eq!(calls[0].id.as_deref(), Some("call_1"));
                assert_eq!(calls[0].name, "set_desired");
                assert_eq!(calls[0].arguments["entity"], "device.lamp_1");
                assert_eq!(calls[0].arguments["value"], true);
            }
            other => panic!("expected ToolCalls, got {other:?}"),
        }

        let plain_resp = serde_json::json!({
            "choices": [{
                "finish_reason": "stop",
                "message": {"role": "assistant", "content": "好的，已经记下了。"}
            }]
        });
        assert_eq!(
            parse_openai_response(&plain_resp).unwrap(),
            ModelOutput::Reply("好的，已经记下了。".into())
        );

        let legacy_resp = serde_json::json!({
            "choices": [{
                "finish_reason": "stop",
                "message": {"role": "assistant", "content": "{\"reply\":\"你好\"}"}
            }]
        });
        assert_eq!(
            parse_openai_response(&legacy_resp).unwrap(),
            ModelOutput::Text("{\"reply\":\"你好\"}".into())
        );
    }
}

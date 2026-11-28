use std::convert::Infallible;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use axum::extract::{Path as UrlPath, Query, State};
use axum::http::{header, StatusCode};
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use futures_util::stream::{self, unfold};
use futures_util::StreamExt;
use serde::{Deserialize, Serialize};
use silkai_adapters::{ChatMessage, Chunk, Content, RunEnd, RunOptions, Usage};
use silkai_sched::JobId;
use tokio::sync::mpsc;

use crate::config::{load_from_path, AppConfig, ConfigError, UiConfig};
use crate::events::{self, Draft, EventLog};
use crate::runtime::{Runtime, RuntimeError};

pub(crate) struct AppState {
    pub(crate) config_path: Option<PathBuf>,
    pub(crate) runtime: tokio::sync::RwLock<Arc<Runtime>>,
    /// Shared across reloads so the history survives a config change.
    pub(crate) events: Arc<EventLog>,
    /// Fixed at startup; changing `[ui]` needs a restart.
    pub(crate) ui: UiConfig,
}

pub async fn app_from_config(cfg: AppConfig) -> Router {
    app_from_config_path(cfg, None).await
}

pub async fn app_from_path(path: impl AsRef<Path>) -> Result<Router, ConfigError> {
    let path = path.as_ref().to_path_buf();
    let cfg = load_from_path(&path)?;
    Ok(app_from_config_path(cfg, Some(path)).await)
}

pub async fn app_from_config_path(cfg: AppConfig, config_path: Option<PathBuf>) -> Router {
    let ui = cfg.ui.clone();
    router(config_path, build_runtime(cfg).await, ui)
}

#[cfg(feature = "test-util")]
pub async fn test_app() -> Router {
    app_from_config(clinic_cfg()).await
}

#[cfg(feature = "test-util")]
pub async fn test_app_with_disabled() -> Router {
    let mut cfg = clinic_cfg();
    cfg.disabled.push(too_big());
    app_from_config(cfg).await
}

#[cfg(feature = "test-util")]
pub async fn test_app_ws() -> Router {
    let mut cfg = clinic_cfg();
    for model in &mut cfg.enabled {
        if model.spec.name == "whisper" {
            model.transport = "websocket".into();
        }
    }
    app_from_config(cfg).await
}

#[cfg(feature = "test-util")]
pub async fn test_app_timeout_ms(ms: u64) -> Router {
    let mut cfg = clinic_cfg();
    cfg.request_timeout = std::time::Duration::from_millis(ms);
    app_from_config(cfg).await
}

/// The clinic app with the status page on or off and an optional token.
#[cfg(feature = "test-util")]
pub async fn test_app_ui(enabled: bool, token: Option<&str>) -> Router {
    let mut cfg = clinic_cfg();
    cfg.ui = UiConfig {
        enabled,
        token: token.map(str::to_string),
    };
    app_from_config(cfg).await
}

#[cfg(feature = "test-util")]
pub async fn test_app_llama_soap() -> Router {
    app_from_config(llama_soap_cfg()).await
}

#[cfg(feature = "test-util")]
fn llama_soap_cfg() -> AppConfig {
    let mut cfg = clinic_cfg();
    for model in &mut cfg.enabled {
        if model.spec.name == "soap" {
            model.engine = "llama.cpp".into();
        }
    }
    cfg
}

async fn build_runtime(cfg: AppConfig) -> Runtime {
    Runtime::new(cfg).await.expect("runtime")
}

fn router(config_path: Option<PathBuf>, rt: Runtime, ui: UiConfig) -> Router {
    let state = state_for(config_path, rt, ui);
    let open = Router::new()
        .route("/health", get(health))
        .route("/v1/models", get(list_models))
        .route("/v1/status", get(status))
        .route("/v1/events", get(events_stream))
        .route("/v1/chat/completions", post(chat_completions))
        .route("/v1/decision", post(decision))
        .route("/v1/files/{model}/{name}", get(file_out))
        .route("/v1/session", get(crate::ws::session));
    let guarded = Router::new()
        .route("/ui", get(ui_page))
        .route("/metrics", get(metrics))
        .route("/admin/reload", post(reload))
        .route_layer(axum::middleware::from_fn_with_state(
            Arc::clone(&state),
            crate::auth::require_token,
        ));
    open.merge(guarded).with_state(state)
}

fn state_for(config_path: Option<PathBuf>, rt: Runtime, ui: UiConfig) -> Arc<AppState> {
    Arc::new(AppState {
        config_path,
        events: rt.events(),
        runtime: tokio::sync::RwLock::new(Arc::new(rt)),
        ui,
    })
}

const UI_PAGE: &str = include_str!("../ui/index.html");

async fn ui_page(State(state): State<Arc<AppState>>) -> Response {
    if !state.ui.enabled {
        return StatusCode::NOT_FOUND.into_response();
    }
    (
        [
            (header::CONTENT_TYPE, "text/html; charset=utf-8"),
            (header::CACHE_CONTROL, "no-store"),
        ],
        UI_PAGE,
    )
        .into_response()
}

async fn metrics(State(state): State<Arc<AppState>>) -> impl IntoResponse {
    let rt = runtime_of(&state).await;
    let body = crate::metrics::render(&rt.status(), &rt.counters());
    (
        [(
            header::CONTENT_TYPE,
            "text/plain; version=0.0.4; charset=utf-8",
        )],
        body,
    )
}

#[derive(Deserialize)]
struct EventsQuery {
    #[serde(default)]
    after: u64,
}

/// Replay the ring after `?after=<seq>`, then follow live. Subscribing
/// before reading the ring means nothing is lost in between; anything that
/// lands in both is dropped from the live side by sequence number.
async fn events_stream(
    State(state): State<Arc<AppState>>,
    Query(q): Query<EventsQuery>,
) -> impl IntoResponse {
    let log = Arc::clone(&state.events);
    let rx = log.subscribe();
    let replay = log.since(q.after);
    let last = replay.last().map(|e| e.seq).unwrap_or(q.after);
    let live = unfold((rx, last), |(mut rx, last)| async move {
        loop {
            match rx.recv().await {
                Ok(e) if e.seq <= last => continue,
                Ok(e) => {
                    let seq = e.seq;
                    return Some((sse_event(&e), (rx, seq)));
                }
                Err(tokio::sync::broadcast::error::RecvError::Lagged(_)) => {
                    return Some((Event::default().data(r#"{"kind":"lagged"}"#), (rx, last)));
                }
                Err(tokio::sync::broadcast::error::RecvError::Closed) => return None,
            }
        }
    });
    let stream = stream::iter(replay.iter().map(sse_event).collect::<Vec<_>>())
        .chain(live)
        .map(Ok::<_, Infallible>);
    Sse::new(stream).keep_alive(KeepAlive::default())
}

fn sse_event(e: &events::Event) -> Event {
    Event::default()
        .id(e.seq.to_string())
        .data(serde_json::to_string(e).unwrap_or_default())
}

async fn health() -> &'static str {
    "ok"
}

/// A file an engine produced for `model`: the clip a video reply links to.
/// Only names the engine could have written are looked up, so nothing
/// outside the model's output directory is reachable through here.
async fn file_out(
    State(state): State<Arc<AppState>>,
    UrlPath((model, name)): UrlPath<(String, String)>,
) -> Response {
    if !silkai_adapters::is_output_name(&name) {
        return StatusCode::NOT_FOUND.into_response();
    }
    let Some(dir) = runtime_of(&state).await.output_dir(&model) else {
        return StatusCode::NOT_FOUND.into_response();
    };
    match tokio::fs::read(dir.join(&name)).await {
        Ok(bytes) => ([(header::CONTENT_TYPE, mime_of(&name))], bytes).into_response(),
        Err(_) => StatusCode::NOT_FOUND.into_response(),
    }
}

fn mime_of(name: &str) -> &'static str {
    match name.rsplit('.').next() {
        Some("webm") => "video/webm",
        Some("webp") => "image/webp",
        Some("avi") => "video/x-msvideo",
        Some("mp4") => "video/mp4",
        Some("png") => "image/png",
        Some("jpg") | Some("jpeg") => "image/jpeg",
        _ => "application/octet-stream",
    }
}

async fn runtime_of(state: &AppState) -> Arc<Runtime> {
    state.runtime.read().await.clone()
}

async fn list_models(State(state): State<Arc<AppState>>) -> Json<ModelList> {
    let rt = runtime_of(&state).await;
    Json(ModelList::from_names(rt.configured_models()))
}

async fn status(State(state): State<Arc<AppState>>) -> Json<crate::status::Status> {
    Json(runtime_of(&state).await.status())
}

#[derive(Deserialize)]
struct ChatRequest {
    model: String,
    #[serde(default)]
    stream: bool,
    #[serde(default)]
    messages: Vec<WireMessage>,
    #[serde(default)]
    max_tokens: Option<u32>,
    #[serde(default)]
    temperature: Option<f32>,
    #[serde(default)]
    tools: Option<serde_json::Value>,
    #[serde(default)]
    tool_choice: Option<serde_json::Value>,
    #[serde(default)]
    logprobs: Option<bool>,
    #[serde(default)]
    top_logprobs: Option<u32>,
}

impl ChatRequest {
    fn options(&self) -> RunOptions {
        RunOptions {
            max_tokens: self.max_tokens,
            temperature: self.temperature,
            tools: self.tools.clone(),
            tool_choice: self.tool_choice.clone(),
            logprobs: self.logprobs,
            top_logprobs: self.top_logprobs,
        }
    }
}

/// One OpenAI-style message as clients send it. `content` is usually a
/// string; newer clients send a list of parts, which is forwarded to the
/// engine as it arrived — an image part is the engine's to interpret, not
/// ours to drop. Engines whose wire format has no place for parts project
/// them to their text.
#[derive(Deserialize)]
struct WireMessage {
    #[serde(default = "default_role")]
    role: String,
    #[serde(default)]
    content: serde_json::Value,
    #[serde(default)]
    tool_calls: Option<serde_json::Value>,
    #[serde(default)]
    tool_call_id: Option<String>,
    #[serde(default)]
    name: Option<String>,
}

fn default_role() -> String {
    "user".into()
}

impl WireMessage {
    fn into_chat(self) -> ChatMessage {
        ChatMessage {
            tool_calls: self.tool_calls,
            tool_call_id: self.tool_call_id,
            name: self.name,
            ..ChatMessage::new(self.role, content_of(self.content))
        }
    }
}

/// A string stays a string and a list of parts stays a list. Anything else is
/// a shape no client should send; it becomes empty text rather than an error,
/// which is what this endpoint has always done with it.
fn content_of(value: serde_json::Value) -> Content {
    match value {
        serde_json::Value::String(s) => Content::Text(s),
        serde_json::Value::Array(parts) => Content::Parts(parts),
        _ => Content::Text(String::new()),
    }
}

async fn chat_completions(
    State(state): State<Arc<AppState>>,
    Json(req): Json<ChatRequest>,
) -> Response {
    let rt = runtime_of(&state).await;
    let opts = req.options();
    let model = req.model;
    let messages = messages_of(req.messages);
    match rt.submit_chat(&model, messages, opts).await {
        Ok((job, rx)) => {
            let meta = Meta::new(job, model);
            finish_chat(&rt, meta, rx, req.stream).await
        }
        Err(err) => submit_error(err).into_response(),
    }
}

/// `POST /v1/decision`: a finite schema answered in one pass, for a model
/// whose engine has the endpoint (llama-server built from the
/// `parallel-decision` branch). Only `model` is read here, to queue the job
/// like any other; the body goes to the engine as it arrived and the reply
/// comes back as the engine wrote it, so the schema and the answer shape
/// are the engine's documentation, not ours.
async fn decision(
    State(state): State<Arc<AppState>>,
    Json(body): Json<serde_json::Value>,
) -> Response {
    let Some(model) = body.get("model").and_then(|m| m.as_str()) else {
        return (StatusCode::BAD_REQUEST, "model is required").into_response();
    };
    let model = model.to_string();
    let rt = runtime_of(&state).await;
    match rt.submit_decision(&model, body).await {
        Ok((job, rx)) => decision_or_timeout(&rt, job, rx).await,
        Err(err) => submit_error(err).into_response(),
    }
}

async fn decision_or_timeout(
    rt: &Runtime,
    job: JobId,
    mut rx: mpsc::Receiver<serde_json::Value>,
) -> Response {
    match tokio::time::timeout(rt.request_timeout(), rx.recv()).await {
        Ok(Some(answer)) => Json(answer).into_response(),
        // The channel closed with nothing on it: the engine refused, and
        // said why, or the job ended without an answer.
        Ok(None) => match rt.take_rejection(job) {
            Some(reason) => (StatusCode::BAD_REQUEST, reason).into_response(),
            None => (
                StatusCode::INTERNAL_SERVER_ERROR,
                "decision ended without an answer",
            )
                .into_response(),
        },
        Err(_) => timeout_drop(rt, job).await,
    }
}

/// The identifying fields every OpenAI-shaped reply carries.
#[derive(Clone)]
struct Meta {
    job: JobId,
    id: String,
    model: String,
    created: u64,
}

impl Meta {
    fn new(job: JobId, model: String) -> Self {
        Self {
            job,
            id: format!("chatcmpl-{}", job.0),
            model,
            created: std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_secs())
                .unwrap_or(0),
        }
    }
}

async fn reload(State(state): State<Arc<AppState>>) -> StatusCode {
    let Some(path) = state.config_path.clone() else {
        return StatusCode::BAD_REQUEST;
    };
    match load_from_path(path) {
        Ok(cfg) => swap_if_idle(&state, cfg).await,
        Err(_) => StatusCode::BAD_REQUEST,
    }
}

async fn swap_if_idle(state: &AppState, cfg: AppConfig) -> StatusCode {
    let mut slot = state.runtime.write().await;
    if running_jobs(&slot) > 0 {
        return StatusCode::CONFLICT;
    }
    state.events.emit(Draft::new("reload"));
    match Runtime::rebuild(cfg, &slot).await {
        Ok(rt) => {
            *slot = Arc::new(rt);
            StatusCode::OK
        }
        Err(_) => StatusCode::INTERNAL_SERVER_ERROR,
    }
}

fn running_jobs(rt: &Runtime) -> u32 {
    rt.status().models.iter().map(|m| m.running).sum()
}

fn messages_of(wire: Vec<WireMessage>) -> Vec<ChatMessage> {
    wire.into_iter().map(WireMessage::into_chat).collect()
}

async fn finish_chat(
    rt: &Runtime,
    meta: Meta,
    rx: mpsc::Receiver<Chunk>,
    stream: bool,
) -> Response {
    if stream {
        stream_or_timeout(rt, meta, rx).await
    } else {
        json_or_timeout(rt, meta, rx).await
    }
}

async fn stream_or_timeout(rt: &Runtime, meta: Meta, mut rx: mpsc::Receiver<Chunk>) -> Response {
    match tokio::time::timeout(rt.request_timeout(), rx.recv()).await {
        Ok(None) => match rt.take_rejection(meta.job) {
            Some(reason) => (StatusCode::BAD_REQUEST, reason).into_response(),
            None => sse_response(meta, None, rx),
        },
        Ok(first) => sse_response(meta, first, rx),
        Err(_) => timeout_drop(rt, meta.job).await,
    }
}

async fn json_or_timeout(rt: &Runtime, meta: Meta, rx: mpsc::Receiver<Chunk>) -> Response {
    match tokio::time::timeout(rt.request_timeout(), collect_run(rx)).await {
        // A run that produced no text and no tool call is the empty answer a
        // rejection hides behind; one that asked for a tool is complete.
        Ok(c) if c.tokens.is_empty() && c.tool_calls.is_empty() => {
            match rt.take_rejection(meta.job) {
                Some(reason) => (StatusCode::BAD_REQUEST, reason).into_response(),
                None => json_completion(&meta, &c),
            }
        }
        Ok(c) => json_completion(&meta, &c),
        Err(_) => timeout_drop(rt, meta.job).await,
    }
}

async fn timeout_drop(rt: &Runtime, job: JobId) -> Response {
    rt.drop_job(job).await;
    StatusCode::GATEWAY_TIMEOUT.into_response()
}

/// Drains a finished job: the text it produced, and whatever the engine
/// said about how it ended.
async fn collect_run(mut rx: mpsc::Receiver<Chunk>) -> Collected {
    let mut c = Collected::default();
    while let Some(chunk) = rx.recv().await {
        match chunk {
            Chunk::Token(t) => c.tokens.push(t),
            Chunk::Reasoning(t) => c.reasoning.push(t),
            Chunk::ToolCalls(v) => merge_tool_calls(&mut c.tool_calls, v),
            Chunk::End(e) => c.end = e,
            Chunk::Reject(_) => {}
        }
    }
    c
}

#[derive(Default)]
struct Collected {
    tokens: Vec<String>,
    reasoning: Vec<String>,
    /// Assembled tool calls, in the order their indices first appeared.
    tool_calls: Vec<serde_json::Value>,
    end: RunEnd,
}

/// Fold one `delta.tool_calls` fragment into the calls assembled so far.
///
/// A streaming engine splits each call across fragments: the first carries the
/// id and function name, later ones carry more of the `arguments` string. The
/// non-streaming reply has to present them whole, so the fragments are merged
/// on `index` — appending arguments, and taking every other field the first
/// time it appears.
fn merge_tool_calls(into: &mut Vec<serde_json::Value>, fragment: serde_json::Value) {
    let Some(items) = fragment.as_array() else {
        return;
    };
    for item in items {
        let idx = item.get("index").and_then(|i| i.as_u64()).unwrap_or(0) as usize;
        if into.len() <= idx {
            into.resize(idx + 1, serde_json::json!({}));
        }
        let slot = &mut into[idx];
        for (key, value) in item.as_object().into_iter().flatten() {
            if key == "index" {
                continue;
            }
            if key == "function" {
                let f = slot
                    .as_object_mut()
                    .expect("tool call slot is an object")
                    .entry("function")
                    .or_insert_with(|| serde_json::json!({}));
                for (fk, fv) in value.as_object().into_iter().flatten() {
                    if fk == "arguments" {
                        // The one field that accumulates rather than replaces.
                        let acc = f["arguments"].as_str().unwrap_or("").to_string();
                        f["arguments"] = serde_json::json!(acc + fv.as_str().unwrap_or(""));
                    } else {
                        f[fk] = fv.clone();
                    }
                }
            } else {
                slot[key] = value.clone();
            }
        }
    }
}

/// The stream: a `: queued` comment, a role chunk, one chunk per token, a
/// closing chunk carrying the engine's finish reason, a usage chunk when the
/// engine counted one, then `[DONE]`.
fn sse_response(meta: Meta, first: Option<Chunk>, rx: mpsc::Receiver<Chunk>) -> Response {
    let start = SsePhase::Comment { meta, first, rx };
    Sse::new(unfold(start, |phase| async move {
        let (event, next) = next_sse(phase).await?;
        Some((Ok::<_, Infallible>(event), next))
    }))
    .into_response()
}

enum SsePhase {
    Comment {
        meta: Meta,
        first: Option<Chunk>,
        rx: mpsc::Receiver<Chunk>,
    },
    Role {
        meta: Meta,
        pending: Option<Chunk>,
        rx: mpsc::Receiver<Chunk>,
    },
    Tokens {
        meta: Meta,
        pending: Option<Chunk>,
        rx: mpsc::Receiver<Chunk>,
    },
    /// Generation is over and the closing chunk is sent; a usage chunk may
    /// still be owed.
    Usage {
        meta: Meta,
        usage: Option<Usage>,
    },
    Stop,
    Done,
}

async fn next_sse(phase: SsePhase) -> Option<(Event, SsePhase)> {
    match phase {
        SsePhase::Comment { meta, first, rx } => Some((
            Event::default().comment("queued"),
            SsePhase::Role {
                meta,
                pending: first,
                rx,
            },
        )),
        SsePhase::Role { meta, pending, rx } => Some((
            Event::default().data(chunk_json(&meta, Delta::Role, None)),
            SsePhase::Tokens { meta, pending, rx },
        )),
        SsePhase::Tokens { meta, pending, rx } => token_or_stop(meta, pending, rx).await,
        SsePhase::Usage { meta, usage } => match usage {
            Some(usage) => Some((
                Event::default().data(usage_chunk_json(&meta, usage)),
                SsePhase::Stop,
            )),
            None => Some((Event::default().data("[DONE]"), SsePhase::Done)),
        },
        SsePhase::Stop => Some((Event::default().data("[DONE]"), SsePhase::Done)),
        SsePhase::Done => None,
    }
}

async fn token_or_stop(
    meta: Meta,
    pending: Option<Chunk>,
    mut rx: mpsc::Receiver<Chunk>,
) -> Option<(Event, SsePhase)> {
    let next = match pending {
        Some(chunk) => Some(chunk),
        None => rx.recv().await,
    };
    match next {
        Some(Chunk::Token(token)) => Some((
            Event::default().data(chunk_json(&meta, Delta::Content(&token), None)),
            SsePhase::Tokens {
                meta,
                pending: None,
                rx,
            },
        )),
        Some(Chunk::Reasoning(text)) => Some((
            Event::default().data(chunk_json(&meta, Delta::Reasoning(&text), None)),
            SsePhase::Tokens {
                meta,
                pending: None,
                rx,
            },
        )),
        // Passed on as the engine framed it, fragments and all: assembling
        // them here would only force the client to take them apart again.
        Some(Chunk::ToolCalls(calls)) => Some((
            Event::default().data(chunk_json(&meta, Delta::ToolCalls(&calls), None)),
            SsePhase::Tokens {
                meta,
                pending: None,
                rx,
            },
        )),
        // `End` is the last thing an engine sends, so the stream closes on it
        // rather than waiting for the channel to drop.
        Some(Chunk::End(end)) => Some(close(meta, end)),
        Some(Chunk::Reject(_)) => Some(close(meta, RunEnd::default())),
        None => Some(close(meta, RunEnd::default())),
    }
}

/// The closing chunk, and what is still owed after it.
fn close(meta: Meta, end: RunEnd) -> (Event, SsePhase) {
    let event = Event::default().data(chunk_json(&meta, Delta::Empty, Some(finish_of(&end))));
    (
        event,
        SsePhase::Usage {
            meta,
            usage: end.usage,
        },
    )
}

/// The trailing usage-only chunk, shaped as OpenAI streams it: no choices,
/// just the counts.
fn usage_chunk_json(meta: &Meta, usage: Usage) -> String {
    serde_json::json!({
        "id": meta.id,
        "object": "chat.completion.chunk",
        "created": meta.created,
        "model": meta.model,
        "choices": [],
        "usage": usage,
    })
    .to_string()
}

enum Delta<'a> {
    Role,
    Content(&'a str),
    Reasoning(&'a str),
    ToolCalls(&'a serde_json::Value),
    Empty,
}

fn chunk_json(meta: &Meta, delta: Delta<'_>, finish: Option<&str>) -> String {
    let delta = match delta {
        Delta::Role => serde_json::json!({"role": "assistant", "content": ""}),
        Delta::Content(text) => serde_json::json!({"content": text}),
        Delta::Reasoning(text) => serde_json::json!({"reasoning_content": text}),
        Delta::ToolCalls(calls) => serde_json::json!({"tool_calls": calls}),
        Delta::Empty => serde_json::json!({}),
    };
    serde_json::json!({
        "id": meta.id,
        "object": "chat.completion.chunk",
        "created": meta.created,
        "model": meta.model,
        "choices": [{
            "index": 0,
            "delta": delta,
            "finish_reason": finish
        }]
    })
    .to_string()
}

fn json_completion(meta: &Meta, c: &Collected) -> Response {
    let (tokens, reasoning, end) = (&c.tokens, &c.reasoning, &c.end);
    let mut body = serde_json::json!({
        "id": meta.id,
        "object": "chat.completion",
        "created": meta.created,
        "model": meta.model,
        "choices": [{
            "index": 0,
            "message": {
                "role": "assistant",
                "content": tokens.concat()
            },
            "finish_reason": finish_of(end)
        }]
    });
    // Omitted rather than guessed when the engine did not report it, or when
    // the job was preempted and the counts describe only its last run.
    if let Some(usage) = end.usage {
        body["usage"] = serde_json::json!(usage);
    }
    // Mirrors the streaming shape, and stays absent for an engine that
    // reports no trace.
    if !reasoning.is_empty() {
        body["choices"][0]["message"]["reasoning_content"] = serde_json::json!(reasoning.concat());
    }
    if !c.tool_calls.is_empty() {
        body["choices"][0]["message"]["tool_calls"] = serde_json::json!(c.tool_calls);
    }
    // Only when the client asked and the engine answered: a reply without
    // them stays byte-for-byte what it was.
    if let Some(logprobs) = &end.logprobs {
        body["choices"][0]["logprobs"] = serde_json::json!({ "content": logprobs });
    }
    Json(body).into_response()
}

/// What the engine said, or `"stop"` when it said nothing — an engine with
/// no reason to give has always been reported as a clean stop.
fn finish_of(end: &RunEnd) -> &str {
    end.finish_reason.as_deref().unwrap_or("stop")
}

/// Status plus the reason as the body, so a client sees why instead of a
/// bare code.
fn submit_error(err: RuntimeError) -> (StatusCode, String) {
    let status = match err {
        RuntimeError::Unknown => StatusCode::NOT_FOUND,
        RuntimeError::Disabled | RuntimeError::TooLarge => StatusCode::BAD_REQUEST,
        RuntimeError::Unavailable => StatusCode::SERVICE_UNAVAILABLE,
        RuntimeError::NoWebsocket => StatusCode::NOT_FOUND,
        RuntimeError::Interrupted | RuntimeError::Engine(_) => StatusCode::INTERNAL_SERVER_ERROR,
    };
    (status, err.to_string())
}

#[derive(Serialize)]
struct ModelList {
    object: &'static str,
    data: Vec<ModelEntry>,
}

#[derive(Serialize)]
struct ModelEntry {
    id: String,
    object: &'static str,
}

impl ModelList {
    fn from_names(names: Vec<String>) -> Self {
        Self {
            object: "list",
            data: names.into_iter().map(ModelEntry::new).collect(),
        }
    }
}

impl ModelEntry {
    fn new(id: String) -> Self {
        Self {
            id,
            object: "model",
        }
    }
}

/// The fixed "clinic" machine from the design spec: a 29 GB bench, a 96 GB
/// shelf, and three fake models. Every router test starts here.
#[cfg(feature = "test-util")]
fn clinic_cfg() -> AppConfig {
    use silkai_sched::clinic::{clinic_models, clinic_resources};
    AppConfig {
        listen: "127.0.0.1:0".into(),
        prefetch_on_start: true,
        request_timeout_secs: 600,
        request_timeout: std::time::Duration::from_secs(600),
        resources: clinic_resources(),
        enabled: clinic_models().into_iter().map(fake_model).collect(),
        disabled: vec![],
        ui: Default::default(),
    }
}

#[cfg(feature = "test-util")]
fn too_big() -> crate::config::ConfiguredModel {
    fake_model(silkai_sched::ModelSpec {
        name: "too-big".into(),
        vram_gb: 40.0,
        ram_gb: 40.0,
        priority: silkai_sched::Priority::Normal,
        exclusive: true,
        slots: 1,
        keep_warm: true,
        gpu: None,
        gpus: Vec::new(),
    })
}

#[cfg(feature = "test-util")]
fn fake_model(spec: silkai_sched::ModelSpec) -> crate::config::ConfiguredModel {
    crate::config::ConfiguredModel {
        engine: "fake".into(),
        path: format!("/models/{}.bin", spec.name),
        url: None,
        cmd: Vec::new(),
        transport: "http".into(),
        idle_timeout_secs: None,
        ctx_size: None,
        output: None,
        params: serde_json::Value::Null,
        spec,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tool_call_fragments_assemble_into_whole_calls() {
        // The shape a streaming engine actually sends: the name first, then the
        // arguments string in pieces. A non-streaming reply owes the client one
        // whole call, so the pieces are joined rather than overwriting.
        let mut calls = Vec::new();
        merge_tool_calls(
            &mut calls,
            serde_json::json!([{
                "index": 0, "id": "call_1", "type": "function",
                "function": {"name": "run_sql", "arguments": ""}
            }]),
        );
        merge_tool_calls(
            &mut calls,
            serde_json::json!([{"index": 0, "function": {"arguments": "{\"sql\":"}}]),
        );
        merge_tool_calls(
            &mut calls,
            serde_json::json!([{"index": 0, "function": {"arguments": "\"SELECT 1\"}"}}]),
        );
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0]["id"], "call_1");
        assert_eq!(calls[0]["function"]["name"], "run_sql");
        assert_eq!(calls[0]["function"]["arguments"], "{\"sql\":\"SELECT 1\"}");
    }

    #[test]
    fn parallel_tool_calls_stay_separate() {
        // Two calls in one turn arrive interleaved. Keeping them apart by index
        // is what stops one corrupt call being handed back instead of two.
        let mut calls = Vec::new();
        merge_tool_calls(
            &mut calls,
            serde_json::json!([
                {"index": 0, "id": "a", "function": {"name": "first", "arguments": "{\"x\":"}},
                {"index": 1, "id": "b", "function": {"name": "second", "arguments": "{\"y\":"}}
            ]),
        );
        merge_tool_calls(
            &mut calls,
            serde_json::json!([
                {"index": 1, "function": {"arguments": "2}"}},
                {"index": 0, "function": {"arguments": "1}"}}
            ]),
        );
        assert_eq!(calls.len(), 2);
        assert_eq!(calls[0]["function"]["arguments"], "{\"x\":1}");
        assert_eq!(calls[1]["function"]["arguments"], "{\"y\":2}");
    }

    #[test]
    fn a_tool_message_round_trips_its_call_id() {
        // The turn that answers a call has to carry the id back, or the engine
        // cannot match the result to the request it made.
        let wire: WireMessage = serde_json::from_value(serde_json::json!({
            "role": "tool", "content": "42", "tool_call_id": "call_1"
        }))
        .expect("a tool turn");
        let chat = wire.into_chat();
        assert_eq!(chat.role, "tool");
        assert_eq!(chat.tool_call_id.as_deref(), Some("call_1"));
        // And it survives serialization back to the engine.
        let sent = serde_json::to_value(&chat).expect("serializable");
        assert_eq!(sent["tool_call_id"], "call_1");
        // A message with no tool fields must not grow empty ones.
        let plain = serde_json::to_value(ChatMessage::user("hi")).expect("serializable");
        assert!(
            plain.get("tool_call_id").is_none(),
            "absent stays absent: {plain}"
        );
        assert!(
            plain.get("tool_calls").is_none(),
            "absent stays absent: {plain}"
        );
    }
}

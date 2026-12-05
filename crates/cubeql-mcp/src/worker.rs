//! A dedicated thread owns inference/device state and borrows its text index within that thread.
//! This avoids self-referential structs and does not require providers/backends to be Send/Sync.
use std::{
    io::Cursor,
    path::{Path, PathBuf},
    sync::mpsc::{self, SyncSender, TrySendError},
    time::{Duration, Instant},
};

use cubeql_code::{
    CodeChunk, CodeIndex, CodeSearchIndex,
    reporting::CodeFilter,
    retrieval::{PrebuiltTextIndex, RetrievalOptions, SearchStrategy, SnapshotTextIndex},
};
use cubeql_embeddings::{
    EmbeddingConfig, EmbeddingProvider, EncoderProcessConfig, HashProvider, ProcessProvider,
    embed_query,
};
use serde_json::{Value, json};
use tokio::sync::oneshot;

use crate::contract::{
    CheckRequest, CheckResponse, CommitRequest, Location, MAX_RESPONSE_BYTES, PreparationRequest,
    ReadRequest, ReadResponse, ReloadRequest, SearchHit, SearchRequest, SearchResponse, Strategy,
    ToolFailure, prefix_end,
};

const QUEUE_CAPACITY: usize = 8;

#[derive(Clone, Debug)]
pub struct ServerOptions {
    pub index: PathBuf,
    /// Optional fixed input path for explicit snapshot reload; never supplied by a tool caller.
    pub reload_index: Option<PathBuf>,
    /// Ready-candidate retention from actual host readiness, in (0, 24h].
    pub preparation_ttl: Duration,
    /// Cooperative host-preparation timeout, in (0, 24h]; does not preempt individual phases.
    pub preparation_timeout: Duration,
    pub model_dir: Option<PathBuf>,
    /// Explicit resident encoder launch profile; incompatible snapshots fail before search.
    pub encoder_config: Option<PathBuf>,
    /// Load only host text/symbol adapters; semantic/hybrid requests then return an explicit error.
    pub text_only: bool,
    /// Explicit authority for live freshness checks. Never use the index's saved root implicitly.
    pub workspace_root: Option<PathBuf>,
    /// Reject other requested strategies instead of silently changing the experiment arm.
    pub search_strategy: Option<Strategy>,
}

pub(crate) enum Request {
    Status,
    Search(SearchRequest),
    Read(ReadRequest),
    Check(CheckRequest),
    Reload(ReloadRequest),
    Prepare(ReloadRequest),
    PreparationStatus(PreparationRequest),
    Cancel(PreparationRequest),
    Commit(CommitRequest),
}
impl Request {
    fn method(&self) -> &'static str {
        match self {
            Self::Status => "snapshot_status",
            Self::Search(_) => "search_code",
            Self::Read(_) => "read_code",
            Self::Check(_) => "check_code",
            Self::Reload(_) => "reload_snapshot",
            Self::Prepare(_) => "prepare_snapshot",
            Self::PreparationStatus(_) => "preparation_status",
            Self::Cancel(_) => "cancel_preparation",
            Self::Commit(_) => "commit_preparation",
        }
    }
}
struct Job {
    request: Request,
    enqueued: Instant,
    reply: oneshot::Sender<Result<Value, ToolFailure>>,
}

#[derive(Clone)]
pub(crate) struct Worker {
    sender: SyncSender<Job>,
}
impl Worker {
    pub async fn start(options: ServerOptions) -> Result<Self, ToolFailure> {
        if options.preparation_ttl.is_zero() || options.preparation_ttl > Duration::from_secs(86400)
        {
            return Err(ToolFailure::invalid(
                "preparation_ttl must be greater than zero and at most 24 hours",
            ));
        }
        if options.preparation_timeout.is_zero()
            || options.preparation_timeout > Duration::from_secs(86400)
        {
            return Err(ToolFailure::invalid(
                "preparation_timeout must be greater than zero and at most 24 hours",
            ));
        }
        let (sender, receiver) = mpsc::sync_channel::<Job>(QUEUE_CAPACITY);
        let (ready, startup) = oneshot::channel();
        let task = move || run(options, receiver, ready);
        std::thread::Builder::new()
            .name("cubeql-retrieval".into())
            .spawn(task)
            .map_err(failed)?;
        startup.await.map_err(|_| {
            ToolFailure::new("unavailable", "retrieval worker exited during startup")
        })??;
        Ok(Self { sender })
    }

    pub async fn call(&self, request: Request) -> Result<Value, ToolFailure> {
        match &request {
            Request::Status => {}
            Request::Search(request) => {
                request.validate()?;
            }
            Request::Read(request) => request.validate()?,
            Request::Check(request) => request.validate()?,
            Request::Reload(request) | Request::Prepare(request) => request.validate()?,
            Request::PreparationStatus(request) | Request::Cancel(request) => request.validate()?,
            Request::Commit(request) => request.validate()?,
        }
        let (reply, response) = oneshot::channel();
        self.sender
            .try_send(Job {
                request,
                enqueued: Instant::now(),
                reply,
            })
            .map_err(|e| match e {
                TrySendError::Full(_) => {
                    ToolFailure::new("busy", "retrieval queue is full; retry later")
                }
                TrySendError::Disconnected(_) => {
                    ToolFailure::new("unavailable", "retrieval worker stopped")
                }
            })?;
        response
            .await
            .map_err(|_| ToolFailure::new("unavailable", "retrieval worker stopped"))?
    }
}

struct SnapshotState {
    id: String,
    resident: Option<CodeSearchIndex>,
    text: PrebuiltTextIndex,
    backend: String,
}
impl SnapshotState {
    fn prepare(id: String, code: CodeIndex, full: bool) -> Result<Self, ToolFailure> {
        Self::from_prebuilt(id, PrebuiltTextIndex::new(code), full)
    }
    fn from_prebuilt(id: String, text: PrebuiltTextIndex, full: bool) -> Result<Self, ToolFailure> {
        if full {
            let device = cubecl::Device::default();
            let resident =
                CodeSearchIndex::from_shared(&device, text.shared_code()).map_err(failed)?;
            Ok(Self {
                id,
                resident: Some(resident),
                text,
                backend: format!("{device:?}"),
            })
        } else {
            Ok(Self {
                id,
                resident: None,
                text,
                backend: "Host".into(),
            })
        }
    }
    fn code(&self) -> &CodeIndex {
        self.text.code()
    }
}

struct Completion {
    reply: oneshot::Sender<Result<Value, ToolFailure>>,
    sequence: u64,
    start: Instant,
    queue_ms: f64,
    method: &'static str,
}
impl Completion {
    fn finish(
        self,
        id: &str,
        provider: &Option<Box<dyn EmbeddingProvider>>,
        result: Result<Value, ToolFailure>,
    ) {
        let result = result.and_then(bounded);
        eprintln!(
            "{}",
            json!({"format_version":1, "event":"request_finished", "request_id":self.sequence,
            "method":self.method, "snapshot_id":id, "queue_ms":self.queue_ms,
            "elapsed_ms":self.start.elapsed().as_secs_f64()*1000.0,
            "strategy":result.as_ref().ok().and_then(|v| v.get("strategy")),
            "candidate_k":result.as_ref().ok().and_then(|v| v.get("candidate_k")),
            "read_chunk_id":(self.method == "read_code").then(|| result.as_ref().ok().and_then(|v| v.get("chunk_id"))).flatten(),
            "checked_chunk_id":(self.method == "check_code").then(|| result.as_ref().ok().and_then(|v| v.get("chunk_id"))).flatten(),
            "freshness":result.as_ref().ok().and_then(|v| v.get("status")),
            "returned_chunk_ids":result.as_ref().ok().and_then(|v| v.get("hits")).and_then(Value::as_array)
                .map(|hits| hits.iter().map(|h| h["chunk_id"].clone()).collect::<Vec<_>>()),
            "embedding_execution":provider.as_ref().map(|p| p.execution_kind()),
            "previous_snapshot_id":result.as_ref().ok().and_then(|v| v.get("previous_snapshot_id")),
            "changed":result.as_ref().ok().and_then(|v| v.get("changed")),
            "error":result.as_ref().err().map(|e| e.code)})
        );
        let _ = self.reply.send(result);
    }
}

struct ReloadTimings {
    preflight_ms: f64,
    prepare_ms: f64,
    text_index_ms: f64,
    reload_ms: f64,
}
fn reload_result(
    state: &SnapshotState,
    previous_id: &str,
    changed: bool,
    provider_reused: bool,
    timings: ReloadTimings,
) -> Value {
    json!({"format_version":1, "source":"snapshot_reload", "previous_snapshot_id":previous_id,
        "snapshot_id":state.id, "changed":changed, "chunks":state.code().chunks().len(),
        "provider_reused":provider_reused, "preflight_ms":timings.preflight_ms, "prepare_ms":timings.prepare_ms,
        "text_index_ms":timings.text_index_ms, "reload_ms":timings.reload_ms})
}

fn run(
    options: ServerOptions,
    receiver: mpsc::Receiver<Job>,
    ready: oneshot::Sender<Result<(), ToolFailure>>,
) {
    run_with_preparer(
        options,
        receiver,
        ready,
        crate::preparation::Preparation::start,
    );
}

fn run_with_preparer(
    options: ServerOptions,
    receiver: mpsc::Receiver<Job>,
    ready: oneshot::Sender<Result<(), ToolFailure>>,
    mut prepare: impl FnMut(
        String,
        String,
        PathBuf,
        Option<EmbeddingConfig>,
        Duration,
        Duration,
    ) -> Result<crate::preparation::Preparation, ToolFailure>,
) {
    let startup_start = Instant::now();
    if options.text_only
        && options
            .search_strategy
            .is_some_and(|s| SearchStrategy::from(s).needs_embedding())
    {
        let _ = ready.send(Err(ToolFailure::invalid(
            "text-only mode cannot restrict search to an embedding strategy",
        )));
        return;
    }
    let workspace = match options
        .workspace_root
        .as_ref()
        .map(|path| cap_std::fs::Dir::open_ambient_dir(path, cap_std::ambient_authority()))
        .transpose()
    {
        Ok(workspace) => workspace,
        Err(error) => {
            let _ = ready.send(Err(failed(error)));
            return;
        }
    };
    let (id, code, mut provider, provider_startup_ms) = match initialize(&options) {
        Ok(value) => value,
        Err(error) => {
            let _ = ready.send(Err(error));
            return;
        }
    };
    let mut state = match SnapshotState::prepare(id, code, provider.is_some()) {
        Ok(state) => state,
        Err(error) => {
            let _ = ready.send(Err(error));
            return;
        }
    };
    state.text.warm_up(SearchStrategy::Hybrid);
    {
        let code = state.code();
        eprintln!(
            "{}",
            json!({"format_version":1, "event":"ready", "snapshot_id":state.id,
                "chunks":code.chunks().len(), "text_only":options.text_only, "backend":state.backend,
                "precision":code.precision(), "workspace_checks":workspace.is_some(),
                "search_strategy":options.search_strategy, "reload_enabled":options.reload_index.is_some(),
                "embedding_model":code.embedding_config().map(|c| c.model.as_str()),
                "embedding_execution":provider.as_ref().map(|p| p.execution_kind()),
                "provider_startup_ms":provider_startup_ms,
                "startup_ms":startup_start.elapsed().as_secs_f64()*1000.0})
        );
        if ready.send(Ok(())).is_err() {
            return;
        }
    }
    let mut sequence = 0u64;
    let mut preparation_sequence = 0u64;
    let mut preparation: Option<crate::preparation::Preparation> = None;
    loop {
        // Housekeeping also runs with no client input; busy jobs are never preempted.
        if let Some(task) = preparation.as_mut() {
            task.poll();
        }
        let received = if preparation.as_ref().is_some_and(|p| p.occupied()) {
            receiver.recv_timeout(Duration::from_millis(100))
        } else {
            receiver
                .recv()
                .map_err(|_| mpsc::RecvTimeoutError::Disconnected)
        };
        let job = match received {
            Ok(job) => job,
            Err(mpsc::RecvTimeoutError::Timeout) => continue,
            Err(mpsc::RecvTimeoutError::Disconnected) => break,
        };
        if job.reply.is_closed() {
            continue;
        }
        if let Some(task) = preparation.as_mut() {
            task.poll();
        }
        sequence += 1;
        let completion = Completion {
            reply: job.reply,
            sequence,
            start: Instant::now(),
            queue_ms: job.enqueued.elapsed().as_secs_f64() * 1000.0,
            method: job.request.method(),
        };
        let code = state.code();
        let result = match job.request {
            Request::Status => Ok(json!({
                "format_version": 1,
                "source": "snapshot_status",
                "snapshot_id": state.id,
                "chunks": code.chunks().len(),
                "dimensions": code.dimensions(),
                "precision": code.precision(),
                "backend": state.backend,
                "text_only": options.text_only,
                "reload_enabled": options.reload_index.is_some(),
                "workspace_checks": workspace.is_some(),
                "search_strategy": options.search_strategy,
                "embedding_id": code.embedding_id(),
                "embedding_config": code.embedding_config(),
                "embedding_execution": provider.as_ref().map(|p| p.execution_kind())
            })),
            Request::Prepare(request) => (|| {
                if request.expected_snapshot_id != state.id {
                    return Err(ToolFailure::new(
                        "snapshot_mismatch",
                        "active snapshot changed before preparation",
                    ));
                }
                let path = options.reload_index.clone().ok_or_else(|| {
                    ToolFailure::new(
                        "reload_disabled",
                        "operator did not configure --reload-index",
                    )
                })?;
                if preparation.as_ref().is_some_and(|p| p.occupied()) {
                    return Err(ToolFailure::new(
                        "preparation_busy",
                        "one preparation is already running or ready; commit or cancel it first",
                    ));
                }
                preparation_sequence += 1;
                let next = prepare(
                    format!("prepare:{preparation_sequence}"),
                    state.id.clone(),
                    path,
                    provider.as_ref().map(|p| p.config().clone()),
                    options.preparation_ttl,
                    options.preparation_timeout,
                )?;
                let result = next.status(&state.id);
                preparation = Some(next);
                Ok(result)
            })(),
            Request::PreparationStatus(request) => (|| {
                let p = preparation.as_ref().ok_or_else(unknown_preparation)?;
                p.check(&request.preparation_id)?;
                Ok(p.status(&state.id))
            })(),
            Request::Cancel(request) => (|| {
                let p = preparation.as_mut().ok_or_else(unknown_preparation)?;
                p.check(&request.preparation_id)?;
                p.cancel()?;
                Ok(p.status(&state.id))
            })(),
            Request::Commit(request) => (|| {
                let p = preparation.as_mut().ok_or_else(unknown_preparation)?;
                p.check(&request.preparation_id)?;
                let candidate = p.take(&state.id, &request.expected_snapshot_id)?;
                let previous_id = state.id.clone();
                let preflight_ms = candidate.preflight_ms;
                let text_index_ms = candidate.text_index_ms;
                let changed = candidate.id != state.id;
                let start = Instant::now();
                if changed {
                    match SnapshotState::from_prebuilt(
                        candidate.id,
                        candidate.text,
                        provider.is_some(),
                    ) {
                        Ok(next) => state = next,
                        Err(error) => {
                            p.finish(Some(ToolFailure::new("reload_failed", &error.message)));
                            return Err(ToolFailure::new("reload_failed", error.message));
                        }
                    }
                }
                let prepare_ms = start.elapsed().as_secs_f64() * 1000.0;
                p.finish(None);
                let mut value = reload_result(
                    &state,
                    &previous_id,
                    changed,
                    provider.is_some(),
                    ReloadTimings {
                        preflight_ms,
                        prepare_ms,
                        text_index_ms,
                        reload_ms: completion.start.elapsed().as_secs_f64() * 1000.0,
                    },
                );
                value["source"] = json!("prepared_snapshot_commit");
                value["preparation_id"] = json!(request.preparation_id);
                Ok(value)
            })(),
            Request::Reload(request) => (|| {
                if request.expected_snapshot_id != state.id {
                    return Err(ToolFailure::new(
                        "snapshot_mismatch",
                        "active snapshot changed; search again before reloading",
                    ));
                }
                let path = options.reload_index.as_ref().ok_or_else(|| {
                    ToolFailure::new(
                        "reload_disabled",
                        "operator did not configure --reload-index",
                    )
                })?;
                let start = Instant::now();
                let candidate = crate::snapshot::load_candidate(
                    path,
                    provider.as_ref().map(|p| p.config()),
                    crate::snapshot::MAX_RELOAD_BYTES,
                )?;
                let preflight_ms = start.elapsed().as_secs_f64() * 1000.0;
                let previous_id = state.id.clone();
                let changed = candidate.snapshot_id != state.id;
                let mut prepare_ms = 0.0;
                let mut text_index_ms = 0.0;
                if changed {
                    let start = Instant::now();
                    let next = SnapshotState::prepare(
                        candidate.snapshot_id,
                        candidate.code,
                        provider.is_some(),
                    )
                    .map_err(|e| ToolFailure::new("reload_failed", e.message))?;
                    prepare_ms = start.elapsed().as_secs_f64() * 1000.0;
                    let start = Instant::now();
                    next.text.warm_up(SearchStrategy::Hybrid);
                    text_index_ms = start.elapsed().as_secs_f64() * 1000.0;
                    state = next;
                }
                Ok(reload_result(
                    &state,
                    &previous_id,
                    changed,
                    provider.is_some(),
                    ReloadTimings {
                        preflight_ms,
                        prepare_ms,
                        text_index_ms,
                        reload_ms: completion.start.elapsed().as_secs_f64() * 1000.0,
                    },
                ))
            })(),
            Request::Search(request)
                if options
                    .search_strategy
                    .is_some_and(|s| s != request.strategy) =>
            {
                Err(ToolFailure::new(
                    "strategy_restricted",
                    "this server restricts search_code to its configured --search-strategy; supply that strategy explicitly",
                ))
            }
            Request::Search(request) => search(
                &state.id,
                code,
                &state.text.text_index(),
                state.resident.as_ref(),
                &mut provider,
                &state.backend,
                request,
            ),
            Request::Read(request) => read(&state.id, code, request),
            Request::Check(request) => check(&state.id, code, workspace.as_ref(), request),
        };
        completion.finish(&state.id, &provider, result);
    }
}

fn unknown_preparation() -> ToolFailure {
    ToolFailure::new("unknown_preparation", "unknown or replaced preparation_id")
}

type Initialized = (String, CodeIndex, Option<Box<dyn EmbeddingProvider>>, f64);
fn initialize(options: &ServerOptions) -> Result<Initialized, ToolFailure> {
    if (options.text_only && (options.model_dir.is_some() || options.encoder_config.is_some()))
        || (options.model_dir.is_some() && options.encoder_config.is_some())
    {
        return Err(ToolFailure::invalid(
            "--encoder-config, --model-dir and --text-only are mutually exclusive",
        ));
    }
    // Hash and parse the same bytes, rather than opening the path twice across a replacement.
    let bytes = std::fs::read(&options.index).map_err(failed)?;
    let id = format!("blake3:{}", blake3::hash(&bytes).to_hex());
    let code = CodeIndex::read_ipc(Cursor::new(bytes)).map_err(failed)?;
    let provider_start = Instant::now();
    let provider = if options.text_only {
        None
    } else {
        Some(saved_provider(
            &code,
            options.model_dir.as_deref(),
            options.encoder_config.as_deref(),
        )?)
    };
    let provider_startup_ms = if options.text_only {
        0.0
    } else {
        provider_start.elapsed().as_secs_f64() * 1000.0
    };
    Ok((id, code, provider, provider_startup_ms))
}

fn saved_provider(
    code: &CodeIndex,
    directory: Option<&Path>,
    encoder_config: Option<&Path>,
) -> Result<Box<dyn EmbeddingProvider>, ToolFailure> {
    let config = code.embedding_config().ok_or_else(|| {
        ToolFailure::invalid("semantic search requires a provider-aware snapshot")
    })?;
    if let Some(path) = encoder_config {
        let options = EncoderProcessConfig::load(path).map_err(failed)?;
        return Ok(Box::new(
            ProcessProvider::spawn(&options, Some(config)).map_err(failed)?,
        ));
    }
    let provider: Box<dyn EmbeddingProvider> = match config.model.as_str() {
        "cubeql-hash-tokens" => {
            if directory.is_some() {
                return Err(ToolFailure::invalid(
                    "hash snapshots do not use --model-dir",
                ));
            }
            eprintln!(
                "Token-hash snapshot: vectors are deterministic fixtures, not learned semantic embeddings."
            );
            Box::new(HashProvider::new(config.dimensions).map_err(failed)?)
        }
        "sentence-transformers/all-MiniLM-L6-v2" => {
            #[cfg(feature = "local-embeddings")]
            {
                Box::new(
                    cubeql_embeddings::MiniLm::from_dir(directory.ok_or_else(|| {
                        ToolFailure::invalid(
                            "MiniLM requires --model-dir; download it separately with cubeql-code",
                        )
                    })?)
                    .map_err(failed)?,
                )
            }
            #[cfg(not(feature = "local-embeddings"))]
            {
                return Err(ToolFailure::invalid(
                    "MiniLM requires --features local-embeddings",
                ));
            }
        }
        _ => {
            return Err(ToolFailure::invalid(
                "unsupported embedding provider; supply --encoder-config for a compatible resident encoder, or use --text-only for lexical/symbol search",
            ));
        }
    };
    config
        .ensure_compatible(provider.config())
        .map_err(failed)?;
    Ok(provider)
}

fn search(
    id: &str,
    code: &CodeIndex,
    text: &SnapshotTextIndex<'_>,
    resident: Option<&CodeSearchIndex>,
    provider: &mut Option<Box<dyn EmbeddingProvider>>,
    backend: &str,
    request: SearchRequest,
) -> Result<Value, ToolFailure> {
    let candidate_k = request.validate()?;
    let strategy = SearchStrategy::from(request.strategy);
    let start = Instant::now();
    let query = if strategy.needs_embedding() {
        let provider = provider.as_mut().ok_or_else(|| {
            ToolFailure::new(
                "unsupported_strategy",
                "text-only server supports only lexical and symbol; select strategy explicitly",
            )
        })?;
        Some(embed_query(provider.as_mut(), &request.query).map_err(failed)?)
    } else {
        None
    };
    let embedding_ms = if query.is_some() {
        start.elapsed().as_secs_f64() * 1000.0
    } else {
        0.0
    };
    let start = Instant::now();
    let filter = CodeFilter {
        language: request.language,
        path_prefix: request.path_prefix,
    };
    // Do not prepare/upload a device selection for host-only requests, even on a full server.
    let selected = text
        .prepare(
            &filter,
            if strategy.needs_embedding() {
                resident
            } else {
                None
            },
        )
        .map_err(failed)?;
    let result = selected
        .query(
            &request.query,
            query.as_ref(),
            RetrievalOptions {
                strategy,
                top_k: request.top_k,
                candidate_k,
                deduplicate: true,
            },
        )
        .map_err(failed)?;
    let hits = result
        .hits
        .into_iter()
        .map(|hit| {
            let chunk = &code.chunks()[hit.row];
            let end = prefix_end(&chunk.source, 240);
            SearchHit {
                location: location(hit.row, chunk),
                score: hit.score,
                provenance: hit.provenance,
                preview: chunk.source[..end].into(),
                preview_truncated: end < chunk.source.len(),
                suppressed_overlap_count: hit.suppressed_overlaps.len(),
            }
        })
        .collect();
    serde_json::to_value(SearchResponse {
        format_version: 1,
        snapshot_id: id.into(),
        source: "snapshot",
        strategy: request.strategy,
        metric: strategy.score_kind(),
        backend: if strategy.needs_embedding() {
            backend
        } else {
            "Host"
        }
        .into(),
        candidate_k,
        hits,
        embedding_ms,
        retrieval_ms: start.elapsed().as_secs_f64() * 1000.0,
    })
    .map_err(failed)
}

fn read(id: &str, code: &CodeIndex, request: ReadRequest) -> Result<Value, ToolFailure> {
    request.validate()?;
    if request.snapshot_id != id {
        return Err(ToolFailure::new(
            "snapshot_mismatch",
            "snapshot_id does not match this server; search again",
        ));
    }
    let chunk = code
        .chunks()
        .get(request.chunk_id)
        .ok_or_else(|| ToolFailure::invalid("unknown chunk_id"))?;
    if request.offset > chunk.source.len() || !chunk.source.is_char_boundary(request.offset) {
        return Err(ToolFailure::invalid(
            "offset must be a UTF-8 boundary within the saved chunk",
        ));
    }
    let remainder = &chunk.source[request.offset..];
    let end = request.offset + prefix_end(remainder, request.max_bytes);
    serde_json::to_value(ReadResponse {
        format_version: 1,
        snapshot_id: id.into(),
        source: "snapshot",
        location: location(request.chunk_id, chunk),
        offset: request.offset,
        next_offset: (end < chunk.source.len()).then_some(end),
        total_bytes: chunk.source.len(),
        text: chunk.source[request.offset..end].into(),
    })
    .map_err(failed)
}

fn location(row: usize, chunk: &CodeChunk) -> Location {
    Location {
        chunk_id: row,
        path: chunk.path.clone(),
        language: chunk.language.clone(),
        symbol: chunk.symbol.clone(),
        start_line: chunk.start_line,
        end_line: chunk.end_line,
        content_hash: chunk.content_hash.clone(),
    }
}

fn check(
    id: &str,
    code: &CodeIndex,
    workspace: Option<&cap_std::fs::Dir>,
    request: CheckRequest,
) -> Result<Value, ToolFailure> {
    request.validate()?;
    if request.snapshot_id != id {
        return Err(ToolFailure::new(
            "snapshot_mismatch",
            "snapshot_id does not match this server; search again",
        ));
    }
    let chunk = code
        .chunks()
        .get(request.chunk_id)
        .ok_or_else(|| ToolFailure::invalid("unknown chunk_id"))?;
    let expected = code.file_hash(&chunk.path);
    let checked = crate::freshness::check_file(
        workspace,
        &chunk.path,
        expected,
        crate::freshness::MAX_CHECK_BYTES,
    );
    serde_json::to_value(CheckResponse {
        format_version: 1,
        snapshot_id: id.into(),
        source: "workspace_check",
        location: location(request.chunk_id, chunk),
        status: checked.status,
        reason: checked.reason,
        expected_file_hash: expected.map(str::to_owned),
        actual_file_hash: checked.actual_hash,
        checked_bytes: checked.bytes,
    })
    .map_err(failed)
}
fn bounded(value: Value) -> Result<Value, ToolFailure> {
    if serde_json::to_vec(&value).map_err(failed)?.len() > MAX_RESPONSE_BYTES {
        return Err(ToolFailure::new(
            "response_limit",
            "result exceeds 512 KiB; request fewer hits or source bytes",
        ));
    }
    Ok(value)
}
fn failed(error: impl std::fmt::Display) -> ToolFailure {
    ToolFailure::new("retrieval_failed", error.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn read_request() -> Request {
        Request::Read(ReadRequest {
            snapshot_id: "test".into(),
            chunk_id: 0,
            offset: 0,
            max_bytes: 8192,
        })
    }

    #[tokio::test]
    async fn saturated_or_disconnected_workers_fail_without_blocking_the_async_runtime() {
        let (sender, receiver) = mpsc::sync_channel(1);
        let (reply, _response) = oneshot::channel();
        assert!(
            sender
                .try_send(Job {
                    request: read_request(),
                    enqueued: Instant::now(),
                    reply,
                })
                .is_ok()
        );
        let worker = Worker { sender };
        let error = worker.call(read_request()).await.unwrap_err();
        assert_eq!(error.code, "busy");
        drop(receiver);
        let error = worker.call(read_request()).await.unwrap_err();
        assert_eq!(error.code, "unavailable");
    }

    #[test]
    fn oversized_results_are_rejected_instead_of_silently_truncated() {
        let small = json!({"text":"small"});
        assert_eq!(bounded(small.clone()).unwrap(), small);
        let large = json!({"text":"x".repeat(MAX_RESPONSE_BYTES)});
        assert_eq!(bounded(large).unwrap_err().code, "response_limit");
    }
}

#[cfg(test)]
mod lifecycle_tests {
    use super::*;
    use crate::preparation::Preparation;
    use cubeql_code::{BuildOptions, build_repository_with_provider};
    use std::sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    };

    fn fixture(timeout: Duration, ttl: Duration) -> (tempfile::TempDir, ServerOptions, String) {
        let dir = tempfile::tempdir().unwrap();
        let source = dir.path().join("source");
        std::fs::create_dir(&source).unwrap();
        let old = dir.path().join("old.arrow");
        let next = dir.path().join("next.arrow");
        let mut provider = HashProvider::new(16).unwrap();
        for (text, path) in [
            ("pub fn original_symbol() { original_marker(); }", &old),
            (
                "pub fn replacement_symbol() { replacement_marker(); }",
                &next,
            ),
        ] {
            std::fs::write(source.join("lib.rs"), text).unwrap();
            let code = build_repository_with_provider(
                &source,
                &BuildOptions::for_embedding(provider.config()).unwrap(),
                None,
                &mut provider,
                2,
            )
            .unwrap()
            .index;
            code.save_ipc(path).unwrap();
        }
        let id = format!(
            "blake3:{}",
            blake3::hash(&std::fs::read(&old).unwrap()).to_hex()
        );
        let options = ServerOptions {
            index: old,
            reload_index: Some(next),
            preparation_ttl: ttl,
            preparation_timeout: timeout,
            model_dir: None,
            encoder_config: None,
            text_only: true,
            workspace_root: None,
            search_strategy: None,
        };
        (dir, options, id)
    }
    async fn controlled_worker(
        options: ServerOptions,
        prepare: impl FnMut(
            String,
            String,
            PathBuf,
            Option<EmbeddingConfig>,
            Duration,
            Duration,
        ) -> Result<Preparation, ToolFailure>
        + Send
        + 'static,
    ) -> (Worker, std::thread::JoinHandle<()>) {
        let (sender, receiver) = mpsc::sync_channel(QUEUE_CAPACITY);
        let (ready, startup) = oneshot::channel();
        let thread =
            std::thread::spawn(move || run_with_preparer(options, receiver, ready, prepare));
        startup.await.unwrap().unwrap();
        (Worker { sender }, thread)
    }
    fn prepare_request(id: &str) -> Request {
        Request::Prepare(ReloadRequest {
            expected_snapshot_id: id.into(),
        })
    }
    fn symbol_request() -> Request {
        Request::Search(SearchRequest {
            query: "original_symbol".into(),
            strategy: Strategy::Symbol,
            top_k: 1,
            candidate_k: Some(10),
            language: None,
            path_prefix: None,
        })
    }
    async fn old_query(worker: &Worker, id: &str) {
        let search = worker.call(symbol_request()).await.unwrap();
        assert_eq!(search["snapshot_id"], id);
        assert_eq!(search["hits"][0]["symbol"], "original_symbol");
        let read = worker
            .call(Request::Read(ReadRequest {
                snapshot_id: id.into(),
                chunk_id: 0,
                offset: 0,
                max_bytes: 100,
            }))
            .await
            .unwrap();
        assert!(read["text"].as_str().unwrap().contains("original_marker"));
    }
    async fn status(worker: &Worker, token: &str) -> Value {
        worker
            .call(Request::PreparationStatus(PreparationRequest {
                preparation_id: token.into(),
            }))
            .await
            .unwrap()
    }
    async fn wait_state(worker: &Worker, token: &str, state: &str) -> Value {
        let deadline = Instant::now() + Duration::from_secs(5);
        loop {
            let value = status(worker, token).await;
            if value["state"] == state {
                return value;
            }
            assert!(Instant::now() < deadline, "wanted {state}: {value}");
            std::thread::sleep(Duration::from_millis(5));
        }
    }
    fn join_worker(thread: std::thread::JoinHandle<()>) {
        let deadline = Instant::now() + Duration::from_secs(5);
        while !thread.is_finished() {
            assert!(Instant::now() < deadline, "worker did not exit");
            std::thread::yield_now();
        }
        thread.join().unwrap();
    }

    #[tokio::test]
    async fn pending_cancel_serves_old_queries_and_retries_only_after_host_release() {
        let (_dir, options, id) = fixture(Duration::from_secs(60), Duration::from_secs(300));
        let (release, gate) = mpsc::channel();
        let mut gate = Some(gate);
        let count = Arc::new(AtomicUsize::new(0));
        let started = count.clone();
        let (worker, thread) =
            controlled_worker(options, move |token, id, path, config, ttl, timeout| {
                started.fetch_add(1, Ordering::SeqCst);
                match gate.take() {
                    Some(gate) => {
                        Preparation::start_after_gate(token, id, path, config, ttl, timeout, gate)
                    }
                    None => Preparation::start(token, id, path, config, ttl, timeout),
                }
            })
            .await;
        let token = worker.call(prepare_request(&id)).await.unwrap()["preparation_id"]
            .as_str()
            .unwrap()
            .to_owned();
        old_query(&worker, &id).await;
        let cancelling = worker
            .call(Request::Cancel(PreparationRequest {
                preparation_id: token.clone(),
            }))
            .await
            .unwrap();
        assert_eq!(cancelling["state"], "cancelling");
        assert_eq!(cancelling["stop_reason"], "cancelled");
        assert_eq!(cancelling["capacity_occupied"], true);
        for _ in 0..3 {
            old_query(&worker, &id).await;
            assert_eq!(
                worker.call(prepare_request(&id)).await.unwrap_err().code,
                "preparation_busy"
            );
        }
        assert_eq!(count.load(Ordering::SeqCst), 1);
        release.send(()).unwrap();
        let terminal = wait_state(&worker, &token, "cancelled").await;
        assert_eq!(terminal["capacity_occupied"], false);
        assert_eq!(terminal["host_task_pending"], false);
        old_query(&worker, &id).await;
        let next = worker.call(prepare_request(&id)).await.unwrap()["preparation_id"]
            .as_str()
            .unwrap()
            .to_owned();
        assert_ne!(next, token);
        assert_eq!(count.load(Ordering::SeqCst), 2);
        assert_eq!(
            worker
                .call(Request::PreparationStatus(PreparationRequest {
                    preparation_id: token
                }))
                .await
                .unwrap_err()
                .code,
            "unknown_preparation"
        );
        wait_state(&worker, &next, "ready").await;
        worker
            .call(Request::Commit(CommitRequest {
                preparation_id: next,
                expected_snapshot_id: id.clone(),
            }))
            .await
            .unwrap();
        assert_ne!(
            worker.call(Request::Status).await.unwrap()["snapshot_id"],
            id
        );
        drop(worker);
        join_worker(thread);
    }

    #[tokio::test]
    async fn deadline_stops_pending_host_without_releasing_capacity_or_switching_active_code() {
        let (_dir, options, id) = fixture(Duration::from_millis(30), Duration::from_secs(300));
        let (release, gate) = mpsc::channel();
        let mut gate = Some(gate);
        let (worker, thread) =
            controlled_worker(options, move |token, id, path, config, ttl, timeout| {
                Preparation::start_after_gate(
                    token,
                    id,
                    path,
                    config,
                    ttl,
                    timeout,
                    gate.take().unwrap(),
                )
            })
            .await;
        let token = worker.call(prepare_request(&id)).await.unwrap()["preparation_id"]
            .as_str()
            .unwrap()
            .to_owned();
        let cancelling = wait_state(&worker, &token, "cancelling").await;
        assert_eq!(cancelling["stop_reason"], "timeout");
        assert_eq!(cancelling["capacity_occupied"], true);
        assert_eq!(
            worker.call(prepare_request(&id)).await.unwrap_err().code,
            "preparation_busy"
        );
        old_query(&worker, &id).await;
        release.send(()).unwrap();
        let terminal = wait_state(&worker, &token, "timed_out").await;
        assert_eq!(terminal["capacity_occupied"], false);
        assert_eq!(terminal["candidate_retained"], false);
        assert_eq!(
            worker
                .call(Request::Commit(CommitRequest {
                    preparation_id: token,
                    expected_snapshot_id: id.clone()
                }))
                .await
                .unwrap_err()
                .code,
            "preparation_timeout"
        );
        old_query(&worker, &id).await;
        drop(worker);
        join_worker(thread);
    }

    #[tokio::test]
    async fn full_real_worker_queue_rejects_overflow_and_skips_cancelled_prepare_without_spawning()
    {
        let (_dir, options, id) = fixture(Duration::from_secs(60), Duration::from_secs(300));
        let (entered, admitted) = mpsc::channel();
        let (allow_setup, setup_gate) = mpsc::channel();
        let (release_host, host_gate) = mpsc::channel();
        let mut host_gate = Some(host_gate);
        let count = Arc::new(AtomicUsize::new(0));
        let started = count.clone();
        let (worker, thread) =
            controlled_worker(options, move |token, id, path, config, ttl, timeout| {
                started.fetch_add(1, Ordering::SeqCst);
                entered.send(()).unwrap();
                setup_gate.recv().unwrap();
                Preparation::start_after_gate(
                    token,
                    id,
                    path,
                    config,
                    ttl,
                    timeout,
                    host_gate.take().unwrap(),
                )
            })
            .await;
        let clone = worker.clone();
        let expected = id.clone();
        let active = tokio::spawn(async move { clone.call(prepare_request(&expected)).await });
        tokio::task::yield_now().await;
        admitted.recv_timeout(Duration::from_secs(5)).unwrap();
        let mut replies = Vec::new();
        for slot in 0..QUEUE_CAPACITY {
            let (reply, response) = oneshot::channel();
            let request = if slot == 0 {
                prepare_request(&id)
            } else {
                symbol_request()
            };
            assert!(
                worker
                    .sender
                    .try_send(Job {
                        request,
                        enqueued: Instant::now(),
                        reply
                    })
                    .is_ok()
            );
            if slot == 0 {
                drop(response);
            } else {
                replies.push(response);
            }
        }
        assert_eq!(worker.call(Request::Status).await.unwrap_err().code, "busy");
        allow_setup.send(()).unwrap();
        let token = active.await.unwrap().unwrap()["preparation_id"]
            .as_str()
            .unwrap()
            .to_owned();
        for response in replies {
            let value = response.await.unwrap().unwrap();
            assert_eq!(value["snapshot_id"], id);
        }
        assert_eq!(count.load(Ordering::SeqCst), 1);
        assert_eq!(
            worker.call(prepare_request(&id)).await.unwrap_err().code,
            "preparation_busy"
        );
        worker
            .call(Request::Cancel(PreparationRequest {
                preparation_id: token.clone(),
            }))
            .await
            .unwrap();
        release_host.send(()).unwrap();
        wait_state(&worker, &token, "cancelled").await;
        old_query(&worker, &id).await;
        drop(worker);
        join_worker(thread);
    }

    #[tokio::test]
    async fn idle_expiry_preserves_handles_and_makes_room_for_a_new_preparation() {
        let (_dir, options, id) = fixture(Duration::from_secs(60), Duration::from_millis(20));
        let worker = Worker::start(options).await.unwrap();
        let token = worker.call(prepare_request(&id)).await.unwrap()["preparation_id"]
            .as_str()
            .unwrap()
            .to_owned();
        let expired = wait_state(&worker, &token, "expired").await;
        assert_eq!(expired["capacity_occupied"], false);
        assert_eq!(expired["candidate_retained"], false);
        assert!(expired["preflight_ms"].is_number());
        assert_eq!(
            worker
                .call(Request::Commit(CommitRequest {
                    preparation_id: token,
                    expected_snapshot_id: id.clone()
                }))
                .await
                .unwrap_err()
                .code,
            "preparation_expired"
        );
        old_query(&worker, &id).await;
        let next = worker.call(prepare_request(&id)).await.unwrap();
        assert_eq!(next["preparation_id"], "prepare:2");
    }

    #[tokio::test]
    async fn disconnect_does_not_join_a_nonpreemptible_host_phase() {
        let (_dir, options, id) = fixture(Duration::from_secs(60), Duration::from_secs(300));
        let (release, gate) = mpsc::channel();
        let mut gate = Some(gate);
        let (worker, thread) =
            controlled_worker(options, move |token, id, path, config, ttl, timeout| {
                Preparation::start_after_gate(
                    token,
                    id,
                    path,
                    config,
                    ttl,
                    timeout,
                    gate.take().unwrap(),
                )
            })
            .await;
        worker.call(prepare_request(&id)).await.unwrap();
        drop(worker);
        join_worker(thread);
        // Worker has exited while the phase is still held. Release the test thread now.
        release.send(()).unwrap();
    }

    #[tokio::test]
    async fn library_options_reject_unbounded_or_zero_limits_before_loading_an_index() {
        let (_dir, mut options, _id) = fixture(Duration::from_secs(60), Duration::from_secs(300));
        options.index = PathBuf::from("intentionally-absent.arrow");
        for invalid in [Duration::ZERO, Duration::from_secs(86401)] {
            let mut bad = options.clone();
            bad.preparation_ttl = invalid;
            assert_eq!(
                Worker::start(bad).await.err().unwrap().code,
                "invalid_request"
            );
            let mut bad = options.clone();
            bad.preparation_timeout = invalid;
            assert_eq!(
                Worker::start(bad).await.err().unwrap().code,
                "invalid_request"
            );
        }
    }
}

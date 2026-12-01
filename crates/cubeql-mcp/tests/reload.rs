//! Exercise the opt-in snapshot reload protocol through the real MCP stdio binary.
use std::{
    fs,
    io::{BufRead, BufReader, Read, Write},
    path::Path,
    process::{Child, ChildStdin, Command, Stdio},
    sync::mpsc::{self, Receiver},
    time::Duration,
};

use cubeql_code::{BuildOptions, CodeIndex, build_repository_with_provider};
use cubeql_embeddings::{EmbeddingConfig, EmbeddingError, EmbeddingProvider, HashProvider};
use serde_json::{Value, json};

const ORIGINAL: &str = "pub fn original_symbol() { original_marker(); }\n";
const UPDATED: &str = "pub fn replacement_symbol() { replacement_marker(); }\n";

struct FixtureProvider {
    inner: HashProvider,
    config: EmbeddingConfig,
}

impl EmbeddingProvider for FixtureProvider {
    fn config(&self) -> &EmbeddingConfig {
        &self.config
    }
    fn embed_documents(&mut self, text: &[&str]) -> Result<Vec<Vec<f32>>, EmbeddingError> {
        self.inner.embed_documents(text)
    }
    fn embed_query(&mut self, text: &str) -> Result<Vec<f32>, EmbeddingError> {
        self.inner.embed_query(text)
    }
}

fn snapshot(root: &Path, source: &str, unsupported: bool) -> CodeIndex {
    fs::create_dir_all(root).unwrap();
    fs::write(root.join("lib.rs"), source).unwrap();
    let inner = HashProvider::new(32).unwrap();
    let mut config = inner.config().clone();
    if unsupported {
        config.model = "reload-test-unsupported-model".into();
    }
    let mut provider = FixtureProvider { inner, config };
    let result = build_repository_with_provider(
        root,
        &BuildOptions::for_embedding(provider.config()).unwrap(),
        None,
        &mut provider,
        2,
    )
    .unwrap();
    result.index
}

fn write_snapshot(root: &Path, source: &str, unsupported: bool) -> std::path::PathBuf {
    let index = snapshot(root, source, unsupported);
    let path = root.join("snapshot.arrow");
    index.save_ipc(&path).unwrap();
    path
}

fn snapshot_id(path: &Path) -> String {
    format!("blake3:{}", blake3::hash(&fs::read(path).unwrap()).to_hex())
}

struct Client {
    child: Child,
    input: Option<ChildStdin>,
    output: Receiver<Result<Value, String>>,
    stderr: Option<std::thread::JoinHandle<String>>,
    next_id: u64,
}

impl Client {
    fn start(index: &Path, reload_index: &Path, text_only: bool) -> Self {
        Self::start_with_policy(index, reload_index, text_only, None, None)
    }

    fn start_with_policy(
        index: &Path,
        reload_index: &Path,
        text_only: bool,
        strategy: Option<&str>,
        workspace_root: Option<&Path>,
    ) -> Self {
        let mut command = Command::new(env!("CARGO_BIN_EXE_cubeql-mcp"));
        command.arg(index).arg("--reload-index").arg(reload_index);
        if text_only {
            command.arg("--text-only");
        }
        if let Some(strategy) = strategy {
            command.arg("--search-strategy").arg(strategy);
        }
        if let Some(workspace_root) = workspace_root {
            command.arg("--workspace-root").arg(workspace_root);
        }
        Self::from_command(command)
    }

    fn start_default(index: &Path) -> Self {
        let mut command = Command::new(env!("CARGO_BIN_EXE_cubeql-mcp"));
        command.arg(index);
        Self::from_command(command)
    }

    fn from_command(mut command: Command) -> Self {
        let mut child = command
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .unwrap();
        let input = child.stdin.take();
        let stdout = child.stdout.take().unwrap();
        let mut stderr = child.stderr.take().unwrap();
        let stderr = Some(std::thread::spawn(move || {
            let mut text = String::new();
            stderr.read_to_string(&mut text).unwrap();
            text
        }));
        let (send, output) = mpsc::channel();
        std::thread::spawn(move || {
            for line in BufReader::new(stdout).lines() {
                let message = line.map_err(|error| error.to_string()).and_then(|line| {
                    serde_json::from_str(&line)
                        .map_err(|error| format!("non-protocol stdout: {line}: {error}"))
                });
                if send.send(message).is_err() {
                    break;
                }
            }
        });
        let mut client = Self {
            child,
            input,
            output,
            stderr,
            next_id: 0,
        };
        let init = client.request(
            "initialize",
            json!({
                "protocolVersion":"2025-11-25", "capabilities":{},
                "clientInfo":{"name":"cubeql-reload-test","version":"1"}
            }),
        );
        assert_eq!(init["result"]["protocolVersion"], "2025-11-25");
        client.send(json!({"jsonrpc":"2.0","method":"notifications/initialized"}));
        client
    }

    fn send(&mut self, message: Value) {
        let input = self.input.as_mut().unwrap();
        writeln!(input, "{message}").unwrap();
        input.flush().unwrap();
    }

    fn request(&mut self, method: &str, params: Value) -> Value {
        self.next_id += 1;
        let id = self.next_id;
        self.send(json!({"jsonrpc":"2.0","id":id,"method":method,"params":params}));
        loop {
            let message = match self.output.recv_timeout(Duration::from_secs(20)) {
                Ok(message) => message.unwrap(),
                Err(error) => {
                    let _ = self.child.kill();
                    let status = self.child.wait();
                    let diagnostics = self.stderr.take().unwrap().join().unwrap();
                    panic!(
                        "MCP response failed: {error}; status={status:?}; stderr:\n{diagnostics}"
                    );
                }
            };
            if message.get("id") == Some(&json!(id)) {
                return message;
            }
            assert!(
                message.get("method").is_some(),
                "unexpected response: {message}"
            );
        }
    }

    fn call(&mut self, name: &str, arguments: Value) -> Value {
        let response = self.request("tools/call", json!({"name":name,"arguments":arguments}));
        assert!(response.get("error").is_none(), "{response}");
        response["result"].clone()
    }

    fn success(&mut self, name: &str, arguments: Value) -> Value {
        let result = self.call(name, arguments);
        assert_eq!(result["isError"], false, "{result}");
        let structured = result["structuredContent"].clone();
        let text: Value =
            serde_json::from_str(result["content"][0]["text"].as_str().unwrap()).unwrap();
        assert_eq!(text, structured);
        structured
    }

    fn error(&mut self, name: &str, arguments: Value, code: &str) {
        let result = self.call(name, arguments);
        assert_eq!(result["isError"], true, "{result}");
        assert_eq!(
            result["structuredContent"]["error"]["code"], code,
            "{result}"
        );
    }

    fn tools(&mut self) -> Vec<Value> {
        self.request("tools/list", json!({}))["result"]["tools"]
            .as_array()
            .unwrap()
            .clone()
    }

    fn batch(&mut self, calls: Vec<(&str, Value)>) -> Vec<Value> {
        assert!((2..=4).contains(&calls.len()));
        let mut ids = Vec::new();
        for (name, arguments) in calls {
            self.next_id += 1;
            let id = self.next_id;
            ids.push(id);
            self.send(json!({"jsonrpc":"2.0","id":id,"method":"tools/call","params":{"name":name,"arguments":arguments}}));
        }
        let mut replies = std::collections::BTreeMap::new();
        while replies.len() < ids.len() {
            let message = self
                .output
                .recv_timeout(Duration::from_secs(20))
                .unwrap()
                .unwrap();
            let Some(id) = message.get("id").and_then(Value::as_u64) else {
                assert!(message.get("method").is_some());
                continue;
            };
            assert!(
                ids.contains(&id) && !replies.contains_key(&id),
                "unexpected reply: {message}"
            );
            assert!(message.get("error").is_none(), "{message}");
            let result = message["result"].clone();
            let text: Value =
                serde_json::from_str(result["content"][0]["text"].as_str().unwrap()).unwrap();
            assert_eq!(text, result["structuredContent"]);
            replies.insert(id, result);
        }
        ids.iter().map(|id| replies.remove(id).unwrap()).collect()
    }

    fn close(mut self) -> String {
        self.input.take();
        let deadline = std::time::Instant::now() + Duration::from_secs(10);
        loop {
            if let Some(status) = self.child.try_wait().unwrap() {
                assert!(status.success());
                break;
            }
            assert!(
                std::time::Instant::now() < deadline,
                "server did not exit on EOF"
            );
            std::thread::sleep(Duration::from_millis(10));
        }
        self.stderr.take().unwrap().join().unwrap()
    }
}

impl Drop for Client {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

fn search(client: &mut Client, symbol: &str) -> Value {
    client.success("search_code", json!({"query":symbol,"strategy":"symbol"}))
}

#[test]
fn reload_is_opt_in_and_has_an_exact_non_open_input_contract() {
    let dir = tempfile::tempdir().unwrap();
    let startup = write_snapshot(&dir.path().join("startup"), ORIGINAL, false);
    let mut child = Client::start_default(&startup);
    let tools = child.tools();
    assert_eq!(tools.len(), 4);
    assert!(tools.iter().all(|tool| tool["name"] != "reload_snapshot"));
    let unknown = child.request(
        "tools/call",
        json!({"name":"reload_snapshot","arguments":{"expected_snapshot_id":format!("blake3:{}", "0".repeat(64))}}),
    );
    assert!(unknown["error"].is_object());
    child.close();

    let target = dir.path().join("future.arrow");
    let mut client = Client::start(&startup, &target, true);
    let tools = client.tools();
    assert_eq!(tools.len(), 9);
    let reload = tools
        .iter()
        .find(|tool| tool["name"] == "reload_snapshot")
        .unwrap();
    assert_eq!(reload["annotations"]["readOnlyHint"], false);
    assert_eq!(reload["annotations"]["destructiveHint"], false);
    assert_eq!(reload["annotations"]["idempotentHint"], false);
    assert_eq!(reload["inputSchema"]["additionalProperties"], false);
    assert_eq!(
        reload["inputSchema"]["required"],
        json!(["expected_snapshot_id"])
    );
    assert_eq!(
        reload["inputSchema"]["properties"]["expected_snapshot_id"]["type"],
        "string"
    );
    assert_eq!(
        reload["inputSchema"]["properties"]
            .as_object()
            .unwrap()
            .len(),
        1
    );
    let current = search(&mut client, "original_symbol");
    let id = current["snapshot_id"].as_str().unwrap().to_owned();
    let before = client.success("snapshot_status", json!({}));
    assert_eq!(before["snapshot_id"], id);
    assert_eq!(before["reload_enabled"], true);
    assert_eq!(before["text_only"], true);
    assert_eq!(before["embedding_execution"], Value::Null);
    let malformed = client.request(
        "tools/call",
        json!({"name":"reload_snapshot","arguments":{"expected_snapshot_id":id,"path":"/etc/passwd"}}),
    );
    assert_eq!(malformed["result"]["isError"], true, "{malformed}");
    assert!(
        malformed["result"]["content"][0]["text"]
            .as_str()
            .unwrap()
            .contains("unknown field")
    );
    client.close();
}

#[test]
fn reload_is_explicit_compare_and_swap_and_keeps_old_state_on_failure() {
    let dir = tempfile::tempdir().unwrap();
    let startup_path = write_snapshot(&dir.path().join("startup"), ORIGINAL, false);
    let startup_id = snapshot_id(&startup_path);
    let target = dir.path().join("reload-target.arrow"); // Deliberately absent at startup.
    let mut client = Client::start(&startup_path, &target, false);
    let initial = search(&mut client, "original_symbol");
    assert_eq!(initial["snapshot_id"], startup_id);
    let old_handle = json!({"snapshot_id":startup_id,"chunk_id":initial["hits"][0]["chunk_id"]});

    client.error(
        "reload_snapshot",
        json!({"expected_snapshot_id":startup_id}),
        "reload_failed",
    ); // Missing target is harmless and does not change the active snapshot.
    assert_eq!(
        search(&mut client, "original_symbol")["snapshot_id"],
        startup_id
    );
    assert_eq!(
        client.success("snapshot_status", json!({}))["snapshot_id"],
        startup_id
    );

    let updated_path = write_snapshot(&dir.path().join("updated"), UPDATED, false);
    fs::copy(&updated_path, &target).unwrap();
    let updated_id = snapshot_id(&target);
    // A valid but stale CAS id is rejected before the target snapshot can be loaded.
    fs::write(
        &target,
        b"corrupt but must not be read for a stale compare-and-swap",
    )
    .unwrap();
    client.error(
        "reload_snapshot",
        json!({"expected_snapshot_id":format!("blake3:{}", "0".repeat(64))}),
        "snapshot_mismatch",
    );
    assert_eq!(
        search(&mut client, "original_symbol")["snapshot_id"],
        startup_id
    );
    fs::copy(&updated_path, &target).unwrap();
    assert_eq!(snapshot_id(&target), updated_id);
    assert_eq!(
        search(&mut client, "original_symbol")["snapshot_id"],
        startup_id
    );
    client.error(
        "reload_snapshot",
        json!({"expected_snapshot_id":"invalid"}),
        "invalid_request",
    );

    let switched = client.success(
        "reload_snapshot",
        json!({"expected_snapshot_id":startup_id}),
    );
    assert_eq!(switched["format_version"], 1);
    assert_eq!(switched["source"], "snapshot_reload");
    assert_eq!(switched["previous_snapshot_id"], startup_id);
    assert_eq!(switched["snapshot_id"], updated_id);
    assert_eq!(switched["changed"], true);
    let active_status = client.success("snapshot_status", json!({}));
    assert_eq!(active_status["snapshot_id"], updated_id);
    assert_eq!(active_status["chunks"], switched["chunks"]);
    assert_eq!(
        active_status["embedding_config"],
        serde_json::to_value(
            cubeql_code::CodeIndex::read_ipc(std::io::Cursor::new(fs::read(&target).unwrap()))
                .unwrap()
                .embedding_config()
        )
        .unwrap()
    );
    assert_eq!(switched["provider_reused"], true);
    for key in [
        "chunks",
        "preflight_ms",
        "prepare_ms",
        "text_index_ms",
        "reload_ms",
    ] {
        assert!(
            switched[key].is_number(),
            "missing numeric {key}: {switched}"
        );
    }
    client.error("read_code", old_handle.clone(), "snapshot_mismatch");
    client.error("check_code", old_handle, "snapshot_mismatch");
    let replacement = search(&mut client, "replacement_symbol");
    assert_eq!(replacement["snapshot_id"], updated_id);
    let new_handle = json!({
        "snapshot_id":updated_id,
        "chunk_id":replacement["hits"][0]["chunk_id"]
    });
    let read = client.success("read_code", new_handle.clone());
    assert_eq!(read["text"], UPDATED.trim_end());

    let noop = client.success(
        "reload_snapshot",
        json!({"expected_snapshot_id":updated_id}),
    );
    assert_eq!(noop["changed"], false);
    assert_eq!(noop["snapshot_id"], updated_id);
    assert_eq!(
        client.success("snapshot_status", json!({}))["snapshot_id"],
        updated_id
    );
    assert_eq!(
        client.success("read_code", new_handle.clone())["text"],
        UPDATED.trim_end()
    );

    fs::write(&target, b"bad IPC snapshot").unwrap();
    client.error(
        "reload_snapshot",
        json!({"expected_snapshot_id":updated_id}),
        "reload_failed",
    );
    assert_eq!(
        search(&mut client, "replacement_symbol")["snapshot_id"],
        updated_id
    );
    assert_eq!(
        client.success("snapshot_status", json!({}))["snapshot_id"],
        updated_id
    );
    fs::File::create(&target)
        .unwrap()
        .set_len(cubeql_mcp::snapshot::MAX_RELOAD_BYTES + 1)
        .unwrap();
    client.error(
        "reload_snapshot",
        json!({"expected_snapshot_id":updated_id}),
        "reload_failed",
    );
    assert_eq!(
        client.success("read_code", new_handle)["text"],
        UPDATED.trim_end()
    );
    // Repeated generations release borrowed adapters and bind text/device metadata together.
    let mut active = updated_id.clone();
    for (path, symbol, expected) in [
        (&startup_path, "original_symbol", &startup_id),
        (&updated_path, "replacement_symbol", &updated_id),
        (&startup_path, "original_symbol", &startup_id),
    ] {
        fs::copy(path, &target).unwrap();
        let value = client.success("reload_snapshot", json!({"expected_snapshot_id":active}));
        assert_eq!(value["snapshot_id"], *expected);
        assert_eq!(search(&mut client, symbol)["snapshot_id"], *expected);
        active = expected.clone();
    }
    client.close();
}

#[test]
fn reload_checks_embedding_compatibility_unless_text_only_is_selected() {
    let dir = tempfile::tempdir().unwrap();
    let startup_path = write_snapshot(&dir.path().join("startup"), ORIGINAL, false);
    let startup_id = snapshot_id(&startup_path);
    let incompatible = write_snapshot(&dir.path().join("incompatible"), UPDATED, true);
    let target = dir.path().join("target.arrow");
    fs::copy(&incompatible, &target).unwrap();
    let incompatible_id = snapshot_id(&target);

    let mut indexed = Client::start(&startup_path, &target, false);
    indexed.error(
        "reload_snapshot",
        json!({"expected_snapshot_id":startup_id}),
        "embedding_mismatch",
    );
    assert_eq!(
        search(&mut indexed, "original_symbol")["snapshot_id"],
        startup_id
    );
    indexed.close();

    let mut text_only =
        Client::start_with_policy(&startup_path, &target, true, Some("lexical"), None);
    let result = text_only.success(
        "reload_snapshot",
        json!({"expected_snapshot_id":startup_id}),
    );
    assert_eq!(result["snapshot_id"], incompatible_id);
    assert_eq!(result["changed"], true);
    let found = text_only.success(
        "search_code",
        json!({"query":"replacement_symbol","strategy":"lexical"}),
    );
    assert_eq!(found["snapshot_id"], incompatible_id);
    assert_eq!(found["backend"], "Host");
    text_only.error(
        "search_code",
        json!({"query":"replacement_symbol","strategy":"symbol"}),
        "strategy_restricted",
    );
    let checked = text_only.success(
        "check_code",
        json!({
            "snapshot_id":incompatible_id,
            "chunk_id":found["hits"][0]["chunk_id"]
        }),
    );
    assert_eq!(checked["status"], "unverifiable");
    assert_eq!(checked["reason"], "workspace_not_configured");
    text_only.close();
}

fn await_preparation(client: &mut Client, token: &Value) -> Value {
    let deadline = std::time::Instant::now() + Duration::from_secs(20);
    loop {
        let value = client.success("preparation_status", json!({"preparation_id":token}));
        if value["state"] != "preparing" && value["state"] != "cancelling" {
            return value;
        }
        assert!(
            std::time::Instant::now() < deadline,
            "preparation did not complete: {value}"
        );
        std::thread::sleep(Duration::from_millis(10));
    }
}

#[test]
fn background_preparation_keeps_old_handles_and_commits_frozen_bytes_explicitly() {
    let dir = tempfile::tempdir().unwrap();
    let startup = write_snapshot(&dir.path().join("old"), ORIGINAL, false);
    let updated = write_snapshot(&dir.path().join("new"), UPDATED, false);
    let old_id = snapshot_id(&startup);
    let new_id = snapshot_id(&updated);
    let target = dir.path().join("target.arrow");
    fs::copy(&updated, &target).unwrap();
    let mut client = Client::start(&startup, &target, false);
    let initial = search(&mut client, "original_symbol");
    let old_handle = json!({"snapshot_id":old_id,"chunk_id":initial["hits"][0]["chunk_id"]});
    let prepared = client.success("prepare_snapshot", json!({"expected_snapshot_id":old_id}));
    let token = prepared["preparation_id"].clone();
    assert_eq!(prepared["state"], "preparing");
    // Search/status/read stay bound to the old active generation before explicit commit.
    assert_eq!(
        search(&mut client, "original_symbol")["snapshot_id"],
        old_id
    );
    assert_eq!(
        client.success("read_code", old_handle.clone())["text"],
        ORIGINAL.trim_end()
    );
    let ready = await_preparation(&mut client, &token);
    assert_eq!(ready["state"], "ready");
    assert_eq!(ready["candidate_snapshot_id"], new_id);
    client.error(
        "prepare_snapshot",
        json!({"expected_snapshot_id":old_id}),
        "preparation_busy",
    );
    // Path replacement after ready cannot mutate the prepared bytes or force another file read.
    fs::write(&target, b"invalid Arrow after preparation").unwrap();
    let commit = client.success(
        "commit_preparation",
        json!({"preparation_id":token,"expected_snapshot_id":old_id}),
    );
    assert_eq!(commit["source"], "prepared_snapshot_commit");
    assert_eq!(commit["snapshot_id"], new_id);
    assert_eq!(commit["provider_reused"], true);
    assert_eq!(
        search(&mut client, "replacement_symbol")["snapshot_id"],
        new_id
    );
    client.error("read_code", old_handle, "snapshot_mismatch");
    client.error(
        "cancel_preparation",
        json!({"preparation_id":token}),
        "already_committed",
    );
    assert_eq!(
        client.success("preparation_status", json!({"preparation_id":token}))["state"],
        "committed"
    );
    client.error(
        "commit_preparation",
        json!({"preparation_id":token,"expected_snapshot_id":new_id}),
        "snapshot_mismatch",
    );
    client.close();
}

#[test]
fn background_failure_cancellation_and_stale_commit_do_not_switch_snapshots() {
    let dir = tempfile::tempdir().unwrap();
    let startup = write_snapshot(&dir.path().join("old"), ORIGINAL, false);
    let updated = write_snapshot(&dir.path().join("new"), UPDATED, false);
    let incompatible = write_snapshot(&dir.path().join("wrong"), UPDATED, true);
    let old_id = snapshot_id(&startup);
    let new_id = snapshot_id(&updated);
    let target = dir.path().join("target.arrow");
    let mut client = Client::start(&startup, &target, false);
    for failure in ["missing", "corrupt", "incompatible"] {
        if failure == "corrupt" {
            fs::write(&target, b"bad IPC").unwrap();
        }
        if failure == "incompatible" {
            fs::copy(&incompatible, &target).unwrap();
        }
        let token = client.success("prepare_snapshot", json!({"expected_snapshot_id":old_id}))["preparation_id"].clone();
        let state = await_preparation(&mut client, &token);
        assert_eq!(state["state"], "failed");
        assert_eq!(
            state["failure"]["code"],
            if failure == "incompatible" {
                "embedding_mismatch"
            } else {
                "reload_failed"
            }
        );
        assert_eq!(
            search(&mut client, "original_symbol")["snapshot_id"],
            old_id
        );
    }
    fs::copy(&updated, &target).unwrap();
    let token = client.success("prepare_snapshot", json!({"expected_snapshot_id":old_id}))["preparation_id"].clone();
    assert_eq!(await_preparation(&mut client, &token)["state"], "ready");
    assert_eq!(
        client.success("cancel_preparation", json!({"preparation_id":token}))["state"],
        "cancelled"
    );
    client.error(
        "commit_preparation",
        json!({"preparation_id":token,"expected_snapshot_id":old_id}),
        "preparation_not_ready",
    );
    let next = client.success("prepare_snapshot", json!({"expected_snapshot_id":old_id}))["preparation_id"].clone();
    client.error(
        "preparation_status",
        json!({"preparation_id":token}),
        "unknown_preparation",
    );
    assert_eq!(await_preparation(&mut client, &next)["state"], "ready");
    client.success("reload_snapshot", json!({"expected_snapshot_id":old_id}));
    client.error(
        "commit_preparation",
        json!({"preparation_id":next,"expected_snapshot_id":new_id}),
        "snapshot_mismatch",
    );
    assert_eq!(
        client.success("preparation_status", json!({"preparation_id":next}))["state"],
        "stale"
    );
    assert_eq!(
        search(&mut client, "replacement_symbol")["snapshot_id"],
        new_id
    );
    client.close();
}

#[test]
fn prepared_noop_preserves_handles_and_background_tools_are_strict_and_opt_in() {
    let dir = tempfile::tempdir().unwrap();
    let startup = write_snapshot(&dir.path().join("old"), ORIGINAL, false);
    let id = snapshot_id(&startup);
    let mut client = Client::start(&startup, &startup, true);
    let token =
        client.success("prepare_snapshot", json!({"expected_snapshot_id":id}))["preparation_id"]
            .clone();
    assert_eq!(await_preparation(&mut client, &token)["state"], "ready");
    let commit = client.success(
        "commit_preparation",
        json!({"preparation_id":token,"expected_snapshot_id":id}),
    );
    assert_eq!(commit["changed"], false);
    assert_eq!(commit["provider_reused"], false);
    assert_eq!(search(&mut client, "original_symbol")["snapshot_id"], id);
    for (name, args) in [
        (
            "prepare_snapshot",
            json!({"expected_snapshot_id":id,"path":"bad"}),
        ),
        (
            "preparation_status",
            json!({"preparation_id":"unknown","path":"bad"}),
        ),
        (
            "cancel_preparation",
            json!({"preparation_id":"unknown","path":"bad"}),
        ),
        (
            "commit_preparation",
            json!({"preparation_id":"unknown","expected_snapshot_id":id,"path":"bad"}),
        ),
    ] {
        assert_eq!(client.call(name, args)["isError"], true);
    }
    client.close();
    let mut default = Client::start_default(&startup);
    let tools = default.tools();
    for name in [
        "prepare_snapshot",
        "preparation_status",
        "cancel_preparation",
        "commit_preparation",
    ] {
        assert!(tools.iter().all(|t| t["name"] != name));
    }
    default.close();
}

#[test]
fn idle_ready_candidate_expires_without_another_tool_call() {
    let dir = tempfile::tempdir().unwrap();
    let startup = write_snapshot(&dir.path().join("old"), ORIGINAL, false);
    let updated = write_snapshot(&dir.path().join("new"), UPDATED, false);
    let mut command = Command::new(env!("CARGO_BIN_EXE_cubeql-mcp"));
    command
        .arg(&startup)
        .arg("--reload-index")
        .arg(&updated)
        .args(["--text-only", "--preparation-ttl-secs", "1"]);
    let mut client = Client::from_command(command);
    let token = client.success(
        "prepare_snapshot",
        json!({"expected_snapshot_id":snapshot_id(&startup)}),
    )["preparation_id"]
        .clone();
    let ready = await_preparation(&mut client, &token);
    assert_eq!(ready["state"], "ready");
    assert_eq!(ready["ready_ttl_ms"], 1000.0);
    // No further tool request is sent: EOF must not be needed to drive reclamation.
    std::thread::sleep(Duration::from_millis(1300));
    let diagnostics = client.close();
    let events = diagnostics
        .lines()
        .filter_map(|line| serde_json::from_str::<Value>(line).ok())
        .filter(|row| row["event"] == "preparation_expired")
        .collect::<Vec<_>>();
    assert_eq!(events.len(), 1, "{diagnostics}");
    assert_eq!(events[0]["preparation_id"], token);
    assert_eq!(events[0]["candidate_snapshot_id"], snapshot_id(&updated));
}

#[test]
fn preparation_limit_flags_reject_zero_out_of_range_and_noninteger_before_startup() {
    for flag in ["--preparation-ttl-secs", "--preparation-timeout-secs"] {
        for value in ["0", "86401", "invalid"] {
            let output = Command::new(env!("CARGO_BIN_EXE_cubeql-mcp"))
                .args(["absent.arrow", flag, value])
                .output()
                .unwrap();
            assert!(!output.status.success());
            assert!(output.stdout.is_empty());
            assert!(String::from_utf8_lossy(&output.stderr).contains(flag));
        }
    }
}

#[test]
fn simultaneous_prepare_and_commit_calls_admit_one_candidate_and_one_transition() {
    let dir = tempfile::tempdir().unwrap();
    let startup = write_snapshot(&dir.path().join("old"), ORIGINAL, false);
    let target = write_snapshot(&dir.path().join("new"), UPDATED, false);
    let old = snapshot_id(&startup);
    let new = snapshot_id(&target);
    let mut client = Client::start(&startup, &target, false);
    let prepares = client.batch(vec![
        ("prepare_snapshot", json!({"expected_snapshot_id":old})),
        ("prepare_snapshot", json!({"expected_snapshot_id":old})),
    ]);
    assert_eq!(prepares.iter().filter(|r| r["isError"] == false).count(), 1);
    let rejected = prepares.iter().find(|r| r["isError"] == true).unwrap();
    assert_eq!(
        rejected["structuredContent"]["error"]["code"],
        "preparation_busy"
    );
    let token = prepares.iter().find(|r|r["isError"]==false).unwrap()["structuredContent"]["preparation_id"].clone();
    let ready = await_preparation(&mut client, &token);
    assert_eq!(ready["state"], "ready");
    assert_eq!(ready["capacity_occupied"], true);
    assert_eq!(ready["candidate_retained"], true);
    assert_eq!(ready["host_task_pending"], false);
    assert_eq!(ready["preparation_timeout_ms"], 180000.0);
    let args = json!({"preparation_id":token,"expected_snapshot_id":old});
    let commits = client.batch(vec![
        ("commit_preparation", args.clone()),
        ("commit_preparation", args),
    ]);
    assert_eq!(commits.iter().filter(|r| r["isError"] == false).count(), 1);
    assert_eq!(
        commits.iter().find(|r| r["isError"] == true).unwrap()["structuredContent"]["error"]["code"],
        "snapshot_mismatch"
    );
    let status = client.success("preparation_status", json!({"preparation_id":token}));
    assert_eq!(status["state"], "committed");
    assert_eq!(status["capacity_occupied"], false);
    assert!(status["preflight_ms"].is_number() && status["text_index_ms"].is_number());
    assert_eq!(
        search(&mut client, "replacement_symbol")["snapshot_id"],
        new
    );
    client.close();
}

#[test]
fn concurrent_commit_and_cancel_leave_one_complete_generation_and_consistent_handles() {
    let dir = tempfile::tempdir().unwrap();
    let startup = write_snapshot(&dir.path().join("old"), ORIGINAL, false);
    let target = write_snapshot(&dir.path().join("new"), UPDATED, false);
    let old = snapshot_id(&startup);
    let new = snapshot_id(&target);
    let mut client = Client::start(&startup, &target, false);
    let token =
        client.success("prepare_snapshot", json!({"expected_snapshot_id":old}))["preparation_id"]
            .clone();
    assert_eq!(await_preparation(&mut client, &token)["state"], "ready");
    let responses = client.batch(vec![
        (
            "commit_preparation",
            json!({"preparation_id":token,"expected_snapshot_id":old}),
        ),
        ("cancel_preparation", json!({"preparation_id":token})),
        ("snapshot_status", json!({})),
        (
            "search_code",
            json!({"query":"original_symbol","strategy":"symbol"}),
        ),
    ]);
    let committed = responses[0]["isError"] == false;
    let active = client.success("snapshot_status", json!({}));
    assert_eq!(
        active["snapshot_id"],
        if committed { new.clone() } else { old.clone() }
    );
    let prep = client.success("preparation_status", json!({"preparation_id":token}));
    assert_eq!(prep["capacity_occupied"], false);
    if committed {
        assert_eq!(
            responses[1]["structuredContent"]["error"]["code"],
            "already_committed"
        );
        assert_eq!(prep["state"], "committed");
        client.error(
            "read_code",
            json!({"snapshot_id":old,"chunk_id":0}),
            "snapshot_mismatch",
        );
        assert_eq!(
            search(&mut client, "replacement_symbol")["snapshot_id"],
            new
        );
    } else {
        assert_eq!(
            responses[0]["structuredContent"]["error"]["code"],
            "preparation_not_ready"
        );
        assert_eq!(responses[1]["isError"], false);
        assert_eq!(prep["state"], "cancelled");
        assert_eq!(prep["stop_reason"], "cancelled");
        assert_eq!(
            client.success("read_code", json!({"snapshot_id":old,"chunk_id":0}))["text"],
            ORIGINAL.trim_end()
        );
    }
    for result in &responses[2..] {
        assert_eq!(result["isError"], false);
        let snapshot = &result["structuredContent"]["snapshot_id"];
        assert!(*snapshot == json!(old) || *snapshot == json!(new));
    }
    let probe = &responses[3]["structuredContent"];
    assert_eq!(
        probe["hits"].as_array().unwrap().len(),
        if probe["snapshot_id"] == old { 1 } else { 0 }
    );
    client.close();
}

#[test]
fn expired_candidate_cannot_commit_and_a_new_token_releases_the_old_record() {
    let dir = tempfile::tempdir().unwrap();
    let startup = write_snapshot(&dir.path().join("old"), ORIGINAL, false);
    let target = write_snapshot(&dir.path().join("new"), UPDATED, false);
    let old = snapshot_id(&startup);
    let new = snapshot_id(&target);
    let mut command = Command::new(env!("CARGO_BIN_EXE_cubeql-mcp"));
    command
        .arg(&startup)
        .arg("--reload-index")
        .arg(&target)
        .args(["--text-only", "--preparation-ttl-secs", "1"]);
    let mut client = Client::from_command(command);
    let token =
        client.success("prepare_snapshot", json!({"expected_snapshot_id":old}))["preparation_id"]
            .clone();
    let deadline = std::time::Instant::now() + Duration::from_secs(10);
    loop {
        let value = client.success("preparation_status", json!({"preparation_id":token}));
        if value["state"] == "expired" {
            assert_eq!(value["capacity_occupied"], false);
            assert_eq!(value["candidate_retained"], false);
            assert!(value["preparation_ms"].is_number());
            break;
        }
        assert!(std::time::Instant::now() < deadline, "{value}");
        std::thread::sleep(Duration::from_millis(20));
    }
    client.error(
        "commit_preparation",
        json!({"preparation_id":token,"expected_snapshot_id":old}),
        "preparation_expired",
    );
    assert_eq!(
        client.success("read_code", json!({"snapshot_id":old,"chunk_id":0}))["text"],
        ORIGINAL.trim_end()
    );
    assert_eq!(search(&mut client, "original_symbol")["snapshot_id"], old);
    let next =
        client.success("prepare_snapshot", json!({"expected_snapshot_id":old}))["preparation_id"]
            .clone();
    assert_ne!(next, token);
    client.error(
        "preparation_status",
        json!({"preparation_id":token}),
        "unknown_preparation",
    );
    assert_eq!(await_preparation(&mut client, &next)["state"], "ready");
    let commit = client.success(
        "commit_preparation",
        json!({"preparation_id":next,"expected_snapshot_id":old}),
    );
    assert_eq!(commit["snapshot_id"], new);
    client.close();
}

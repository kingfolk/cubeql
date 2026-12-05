# MCP snapshot reload contract

The MCP server's reload source is a fixed path selected by the operator at startup. A request
selects a previously configured reload source by its tool name and supplies an
`expected_snapshot_id`; requests never carry a filesystem path. The server reads and validates
the candidate before changing the active snapshot.

Preflight opens one regular file, checks its reported size, reads at most the configured byte
limit plus one byte, and rejects growth beyond that limit. MCP uses a fixed 512 MiB replacement limit; library preflight callers supply their own bound. It
hashes the bounded byte buffer with BLAKE3 and parses that same buffer as CubeQL IPC, producing
an identity of the form `blake3:<hex>`. This ties the identity to the exact bytes parsed. The
input-byte limit does not bound decoded memory use or parsing time.

When semantic search is configured, a candidate must include a provider-aware embedding
configuration exactly compatible with the active provider, including dimensions, model and
revision, normalization, implementation, pooling, token limit, prefixes, and artifact hashes.
Text-only operation can accept valid legacy snapshots without a provider contract.

The candidate remains immutable during preflight. During a switch, the old and candidate
snapshots may coexist in memory while the candidate's text index is prepared and warmed and its
resident vector index is uploaded. The embedding model/provider is reused; reload does not
create or download another model. Reload work shares the serialized worker queue, so a large
candidate can temporarily delay searches and checks. A failed preflight or preparation leaves
the old snapshot active. A successful switch changes the current snapshot identity; requests
carrying an older ID fail with `snapshot_mismatch`.

## Opt-in session switching

```sh
cubeql-mcp initial.arrow --reload-index reload.arrow --encoder-config encoder.json
```

The additive `snapshot_status` tool is always available. The default catalog contains four
tools; with `--reload-index`, it contains five. Without `--reload-index`, `reload_snapshot` is
omitted from the catalog and callable router.
The target may be absent at startup; it is opened only on an explicit `reload_snapshot` call.
The operator grants read authority to this fixed path. Do not configure it inside a directory
that an untrusted participant can replace. The tool accepts no path, encoder configuration,
workspace root, or strategy change. Text-only sessions need no encoder configuration.

Build a new snapshot with the existing `cubeql-code update` command and publish the completed
file using a same-filesystem atomic rename to the configured reload path. Never write an IPC
file in place while it may be read. Snapshot identity binds the exact parsed bytes, but a
loader cannot make an in-place concurrent writer produce a coherent publication.

```json
{"name":"reload_snapshot","arguments":{"expected_snapshot_id":"blake3:<current 64-digit hash>"}}
```

Obtain the expected ID from a recent `search_code` response. The compare-and-swap check occurs
when the serialized worker executes the request, before opening the target. A stale expected
ID returns `snapshot_mismatch`. A queued request can therefore become stale before execution.
Malformed IDs or unknown fields fail validation. Reload has readOnlyHint=false and
idempotentHint=false because it changes session state and the configured target can change.
It never writes repository files, rebuilds an index, or runs document encoding.

A successful response has format_version=1, source=snapshot_reload, previous_snapshot_id,
snapshot_id, changed, chunks and provider_reused. Identical bytes return changed=false and
preserve all handles. `provider_reused` is true only when an actual semantic provider remains
loaded; text-only sessions report false. Changed snapshots rebuild device vectors and host
text/symbol tables. The model is not restarted, and the launch profile is not reread.

All fallible file/format/embedding/device preparation completes while the old state remains
owned. The worker then releases old adapters, replaces the owning snapshot, builds the new
infallible host tables, and acknowledges the switch. Ordinary errors keep the old snapshot;
process aborts, allocation failures and panics are not recoverable rollback guarantees.
No request can interleave with preparation or observe a partially switched generation.
Old snapshots are dropped, not retained as a historical cache. A content ID can become valid
again if the operator deliberately reloads exactly the same earlier bytes.

`preflight_ms` covers bounded input reading, hashing, parsing and compatibility; `prepare_ms`
covers candidate resident-index construction; `text_index_ms` covers new host-table warmup.
`reload_ms` covers worker execution through the completed switch, including old-state release,
without queue wait or client transport. No-op replies have zero prepare/text-index times.
Existing request_finished traces retain queue_ms and elapsed_ms and add reload outcome IDs.
There is no hard parsing/upload timeout, memory cap or nonblocking-search promise. Up to eight
jobs can queue behind the active request; excess requests still return busy. Cancelled queued
calls are skipped, but an admitted reload may complete after the caller stops waiting.
After uncertain completion, call `snapshot_status` to inspect the active snapshot ID once the
worker is available, then search for handles if the generation changed. Status uses the same
bounded serialized queue as reload and other tools: it may queue or return `busy`, and is not a
nonblocking liveness or in-flight health probe. It does not read files, infer, create a device or
reload.

Source `read_code` and `check_code` require the new snapshot_id after changed success.
Search remains snapshot-local; freshness checks retain the original explicitly configured
workspace capability. Reload never adopts the candidate's saved workspace root or changes a
configured strategy restriction. Updating source files alone does not refresh the active session.

Library callers constructing `ServerOptions` now set `reload_index: None` for the existing
behavior or `Some(path)` to opt in. No snapshot persistence or search/read response version is
changed. This feature changes lifecycle behavior, not ranking policy or relevance judgments.

## Run local incremental-update acceptance

`tools/mcp_reload_smoke.py` runs a create-new two-file fixture through index, update,
MCP discovery, failed reload retention, explicit changed reload, stale-handle rejection,
source freshness, and a no-op reload. It accepts a trusted local encoder profile or uses
hash fixtures. See the [measured CodeRank lifecycle report](../benchmarks/retrieval/mcp-reload-2026-11-20-700cdc4/README.md)
for exact commands, independent encoder PID/load receipts, timing and memory limits.
This is separate from retrieval-quality validation and the deferred human-review backlog.

Reload does not restart an unhealthy encoder or change its configuration; recover a failed
provider by restarting the server. The replacement byte limit does not change initial-load behavior.

For larger saved indexes, [scale profiling](mcp-scale-profile.md) measures three
metadata-only switches, actual queued probes, and sampled MCP/encoder RSS without
re-encoding documents. These are lifecycle observations, not relevance validation.


## Background preparation and explicit commit

With `--reload-index PATH`, four additional tools support preparing a replacement while
old queries/read/check handles continue to use the active snapshot:

1. `prepare_snapshot {"expected_snapshot_id":"blake3:…"}` returns a session-local
   `preparation_id`. It captures the current content identity and starts one host thread.
2. `preparation_status {"preparation_id":"prepare:1"}` reports `preparing`, `ready`,
   `cancelling`, `cancelled`, `failed`, `stale` or `committed`. These are queued worker
   requests, so they can wait behind inference/commit. A ready candidate is not active.
3. `commit_preparation {"preparation_id":"prepare:1","expected_snapshot_id":"blake3:…"}`
   requires a ready token and the same active content identity captured at prepare time.
   It creates resident vectors on the retrieval thread, then swaps the complete state.
   The encoder object, workspace authority and strategy policy are retained. Changed
   success invalidates old handles. Re-query after uncertain completion. Same-byte commit
   is a no-op; content identity may recur if identical bytes are restored (no monotonic epoch).
4. `cancel_preparation {"preparation_id":"prepare:1"}` requests cooperative cancellation
   at boundaries before reading, after parsing and after text preparation. It discards
   a ready candidate. It cannot undo a commit or interrupt an individual parsing/warmup phase.

There is one running task or ready candidate per server, plus one retained status record.
Starting another while occupied returns `preparation_busy`; terminal history is replaced on
next successful start, and old tokens then return `unknown_preparation`. A cancelling thread
still occupies capacity until it exits. On server shutdown it is signalled and detached;
process exit terminates it. No model/device state crosses into this host thread.

The loader checks the same bounded regular-file input and exact encoder configuration as
synchronous reload. A prepared candidate owns the parsed bytes' code and text tables;
changing the input path after readiness cannot change that candidate. Commit does not reread
that path. Both the supplied current identity and captured preparation baseline must match
at commit time; a stale ready candidate is discarded. Failed parse/compatibility/device
preparation leaves the active generation intact; device failure consumes the candidate and
is recorded as failed. Panics in the host task become failed status; process allocation aborts
and device panics are not recoverable promises.

This moves parsing and host table construction off the retrieval worker. CPU contention,
model inference, queued requests, candidate destruction, device upload and old-generation
release can still cause latency. The 512 MiB encoded-file bound is not a decoded-memory limit;
old/new code and tables coexist. Status is polled, not pushed. There is no automatic file watch,
commit, model reload, document encoding or hard deadline. A sub-500ms commit pause is a
measurement target, not an API guarantee. Synchronous `reload_snapshot` remains available
and retains its blocking semantics; it can make a prepared baseline stale.


## Candidate retention

`--preparation-ttl-secs` sets ready-candidate retention (default 300 seconds, allowed 1–86400).
The library `ServerOptions.preparation_ttl` accepts a positive duration up to 24 hours.
Retention starts when the host thread finishes preparing, not when a client first polls.
The retrieval worker checks on each job and wakes every 100ms while idle. A long active
query/commit may delay reclamation; this is not a hard wall-clock memory deadline.

An unused ready candidate becomes `expired`, releases its host snapshot/tables, and frees
preparation capacity. Its token/status record and candidate identity remain until the next
preparation starts. `commit_preparation` then returns `preparation_expired` when its identity
checks match; start a fresh preparation. Expiry never changes the active generation or its
read/check handles. A candidate already accepted for commit is no longer subject to ready
retention. `preparation_status` includes `ready_ttl_ms`. The worker emits one
`preparation_expired` stderr diagnostic when reclaiming; no model or caller file path is added.

Payload ownership is released, but allocator caching/shared pages mean this does not promise
an immediate RSS decrease. The default five-minute operator window is a retention policy,
not a performance result. Synchronous reload has no retained candidate and is unaffected.


## Cooperative preparation timeout and release feedback

`--preparation-timeout-secs` sets the host-preparation deadline (default 180 seconds,
allowed 1–86400). The library `ServerOptions.preparation_timeout` accepts a positive
duration up to 24 hours. The deadline begins before spawning the host thread and covers
its input parsing and text preparation. It does not cover later ready retention, device
commit or time queued before the prepare request executes.

The host checks before input loading, after parsing and before publishing either success
or failure. The retrieval worker also requests a stop when it observes the deadline while
the host task is pending. A single phase cannot be preempted. A timeout can therefore report
`cancelling` with `stop_reason:"timeout"` while `capacity_occupied:true`; a new prepare still
returns `preparation_busy`. Once the host thread exits and its output is reclaimed, state
becomes `timed_out`, capacity becomes false, and commit returns `preparation_timeout` when
snapshot identity checks match. A late successful result cannot be committed.

Manual cancellation uses `stop_reason:"cancelled"` and finishes as `cancelled`. The first
observed stop request wins and repeated calls do not rewrite its reason or timestamp.
A ready candidate completed before the deadline is governed by ready TTL, not a delayed
status poll; manually discarding it remains manual cancellation. Idle housekeeping keeps
observing pending tasks, but a long active query may delay observation. These are cooperative
bounds, not hard wall-clock or memory guarantees; process shutdown does not join a stuck phase.

Preparation status adds the following metadata without changing tool arguments/catalogs:

| Field | Meaning |
|---|---|
| `preparation_timeout_ms` | Configured host-preparation deadline duration. |
| `stop_reason`, `stop_requested_ms` | First observed stop reason and monotonic offset from start; null before a stop. |
| `capacity_occupied` | A host task/output or ready candidate still occupies the single slot. |
| `host_task_pending` | A host join handle is pending; it may be running or completed awaiting reclamation. |
| `candidate_retained` | A ready host payload is retained. |
| `elapsed_ms` | Age since start, frozen on terminal transition/reclamation; includes ready retention. |
| `preparation_ms` | Time from start to successful background readiness, null if none was published. |

Successful preparation phase timings remain available after commit, expiry, ready
cancellation or stale rejection. Unavailable timings stay null. Terminal status retains its
reason/timing values until the next successful preparation replaces the one-record history.
Expiry/cancellation does not imply an immediate decrease in allocator RSS, and neither can
change an already committed generation.

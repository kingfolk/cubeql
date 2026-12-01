# Saved-snapshot MCP scale profiling

This opt-in tool measures lifecycle cost on an existing code snapshot without document
encoding, source editing, or retrieval-quality scoring. It combines the queued
[snapshot status tool](mcp-code-search.md) with explicit reload. Independent human review
remains a separate deferred workflow; this profile does not satisfy a relevance target.

## Build and run

Build against a compatible CubeCL sibling checkout. The recorded run uses CubeCL
`5037c0639ce3b1205392bdbe43dcf25e2ea09e29` (0.11); newer CubeCL versions can have incompatible
feature names. Preserve unrelated/dirty checkouts and use an isolated sibling layout
`workspace/cubeql` and `workspace/cubecl` at the recorded revisions when reproducing.

```sh
cargo build --locked -p cubeql-mcp -p cubeql-code --bins --example repack_snapshot
python3 -B tools/mcp_scale_profile.py \
  --binary /absolute/path/to/cubeql-mcp \
  --repacker /absolute/path/to/examples/repack_snapshot \
  --snapshot /absolute/path/to/preserved.arrow \
  --expected-sha256 <64-lowercase-hex-digits> \
  --encoder-config /absolute/path/to/trusted-local-encoder.json \
  --output /new/output/directory
```

The snapshot checksum is required and rechecked after execution. Configured model and
binary/producer inputs are fingerprinted before and after. Use `--text-only` instead of an
encoder for a declared host-only condition, or omit both for a supported built-in provider.
A trusted encoder profile may execute arbitrary code; the tool never downloads a model or
starts a paid API/agent task itself. Its intended condition uses a pinned local encoder.

Outputs are create-new; failed attempts retain failure.json and raw captures, without a
completion manifest. Defaults are 180 seconds per native command/pipelined RPC group,
50 ms nominal sampling interval, and a 6 GiB sampled summed-RSS abort threshold. These are
work bounds for the measurement, not a production memory cap or latency guarantee. Process
visibility and cleanup currently require POSIX. Preserve failed attempts; choose a new output
directory for any separately declared retry.

## Same payload, different lifecycle identity

The `repack_snapshot` example validates the original code IPC and creates a new file with
only the `cubeql.profile.repacked` schema metadata key added. It never loads a model/device.
It preserves every existing column, field, source chunk, precision, embedding contract and
other metadata. After writing, it reparses the output and checks exact columns/chunks/config
and metadata. A streaming IPC/BLAKE3 fingerprint excludes only the added marker and must
match for original and candidate. The native report records both byte-derived snapshot IDs,
payload fingerprint, shapes and byte sizes. It refuses existing output or an already-marked
input. Invalid inputs/tags fail before output creation; an I/O failure can leave a partial new
file for diagnosis.

This creates a real changed-snapshot reload with unchanged source/vectors, rather than a
same-ID no-op. It is not an incremental source-edit benchmark; use
[mcp_reload_smoke.py](../tools/mcp_reload_smoke.py) for that smaller lifecycle acceptance.

## Requests and timing

One session performs initial status and a warmup query, then three switches:
original → marked candidate → original → marked candidate. Each group sends reload first,
waits 50 ms, then sends status, symbol search and semantic search (lexical in text-only mode).
The four calls share one bounded deadline and responses are matched by JSON-RPC ID; duplicate
or unexpected IDs poison the session. The experiment stays below the eight-job queue bound.

Actual worker completion records retain queue_ms and elapsed_ms for each probe. Reload phases
separate preflight, resident-index preparation and text-table construction. No queue delay is
inferred solely from dispatch timing. Dispatch/read scheduling deliberately delays observing
some replies, so client wall time is not an isolated server latency. Status reports the
committed generation when the worker executes it; it is not an out-of-band liveness probe.
Three sequential cycles are not independent performance samples, a load test, a production
P95, or an old/new speed comparison. The sampler's overhead is not isolated.

## Memory boundaries

The sampler repeatedly reads POSIX pid/ppid/RSS and selects the MCP process plus current
recursive descendants, including an encoder in a different process group. It records all
selected PIDs, parent IDs, per-process RSS, sample times and their sum. The maximum is the
**maximum observed summed RSS**, not the exact peak or private/physical memory. Shared pages
may be counted more than once; short transients, reparented/exited processes and time between
samples can be missed. The actual sample gaps are available in memory.json.

Sampling starts just after MCP launch and covers startup, warmup, publishing and switches.
The repack command and the Python measurement process are outside that sampled process tree.
The source/candidate snapshots coexist during ordinary switch preparation. If an observed
sum exceeds the configured guard, the tool terminates its own MCP server and closes the
private session to clean descendants. A sampling failure also aborts; it is not reported as
successful resource evidence. Raw records remain. An instrumented local encoder may add
independent model-load/PID and cumulative self-reported high-water observations.

The manifest binds all local run outputs. Large Arrow/model/binary assets may remain outside
a published evidence bundle with explicit retained checksums; an archive verifier cannot
recompute their payload from checksums alone. Source and build receipts identify bytes, not
hermetic execution, reviewer identity, or training provenance.

The [recorded 27,289-chunk run](../benchmarks/retrieval/mcp-scale-2026-11-29-dc05087/README.md)
retains individual pause/queue values, visible process-tree samples, independent encoder
lifetime events and a model-free verifier. It does not establish a production pause target.


For a separately declared same-payload synchronous/background comparison using retained
candidate files, see [background preparation measurement](mcp-background-profile.md).
The original measurement and its blocking-reload evidence remain unchanged.

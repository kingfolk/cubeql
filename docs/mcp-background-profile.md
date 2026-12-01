# Background snapshot preparation measurement

[Background preparation](mcp-snapshot-reload.md#background-preparation-and-explicit-commit)
separates CPU parsing/text preparation from explicit resident snapshot commit. The
`preparation_status` result uses `failure` for a failed job; job failure is status data,
whereas an invalid token/tool call is an MCP tool error.

Build with the compatible CubeCL revision described in [scale profiling](mcp-scale-profile.md).
Preserve newer/dirty dependency checkouts; the published run used an isolated source export
with CubeCL `5037c0639ce3b1205392bdbe43dcf25e2ea09e29`, not a dependency migration.

```sh
cargo build --locked -p cubeql-mcp
python3 -B tools/mcp_background_profile.py \
  --binary /absolute/path/to/cubeql-mcp \
  --snapshot /absolute/path/to/original.arrow \
  --candidate /absolute/path/to/marked.arrow \
  --repack-receipt /absolute/path/to/repack.stdout \
  --expected-sha256 <original-sha256> \
  --expected-candidate-sha256 <marked-sha256> \
  --encoder-config /absolute/path/to/trusted-local-encoder.json \
  --output /new/output/directory
```

The tool reuses a native same-payload `repack_snapshot` receipt and saved candidate, verifies
both file SHA-256 values before/after, and checks observed content identities/config/row count
through the server. Generate that receipt using [the native helper](mcp-scale-profile.md#same-payload-different-lifecycle-identity)
if it does not already exist. Receipt assertions alone do not rederive the excluded large
payload; retain the input files and native report. No document encoder, file indexing or
relevance labels are used. A trusted local encoder profile executes its configured program;
this experiment must not point at a paid API/agent profile.

A fresh MCP process runs each arm, in fixed order: synchronous then background. Both perform
three original → marked → original → marked switches, with fixed query
`TriviallyUnrollable`, top_k=1 and candidate_k=100. The background arm polls status, symbol and
semantic search while preparing, checks all old-generation IDs/hits, then explicitly commits.
It polls every 100ms after replies. The final readiness poll still searches the old generation.
This extra workload and fixed order prevent treating the difference as an isolated causal
speedup. Use `--text-only --query load_legacy_settings` for the recorded tiny host fixture;
its result is a protocol preflight, not comparable retrieval quality.

Each switch dispatches commit/reload, waits 50ms, then status/symbol/semantic probes. Actual
RMCP admission can differ from dispatch order; a concurrent probe may see either complete
generation. A final sequential status must see the committed generation. Worker stderr
provides actual `queue_ms` and `elapsed_ms`; client reply times also include deliberate
read delays and transport. Background preflight/text timings describe prior work, whereas
`reload_ms` in a prepared commit describes that commit call, not prepare-to-ready latency.

Bounds are fixed at 180 seconds per request group/preparation polling phase, 50ms nominal
RSS sampling and a 6 GiB sampled summed-RSS abort guard. The sampler overhead is included;
RSS sums can double-count shared pages and miss transients. These are neither exact peaks
nor physical/private memory, and the guard is not a hard memory cap. Group phase timestamps
only bound approximate sample windows; they do not identify an allocation phase precisely.
An encoder's separate cumulative high-water mark must not be added to nonconcurrent samples.

Outputs are create-new, with raw stdin/stdout/stderr, calls, worker completions, sampled
process ancestry, before/after fingerprints and manifests. Failures retain raw evidence
and failure.json without a success manifest. The first small attempt exposed a client
compatibility issue with `error:null` in preparation status; its raw failure is retained.
The field was renamed `failure` and the second small attempt passed before the full run.
The first failed runner source/binary was not archived in full; its hashes/raw captures
are diagnostic history, not a reproducible completed measurement.

[Recorded 27,289-chunk comparison](../benchmarks/retrieval/mcp-background-2026-11-30-041159a/README.md)
observed prepared commit worker times of 117–144ms in three switches. That meets the declared
500ms target for these three observations, and does not establish a production percentile,
latency guarantee, changed-source performance, quality gain or agent/token benefit.
Independent human review remains deferred in backlog; fusion defaults are unchanged.

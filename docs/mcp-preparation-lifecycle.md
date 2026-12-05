# Preparation lifecycle controls and concurrency acceptance

The background snapshot path now bounds unused candidate retention and requests a
cooperative stop for overlong preparation. Search/read/check continue to use the active
snapshot until a successful explicit commit. No retrieval strategy, label or fusion weight
changes in this stack.

```sh
cubeql-mcp original.arrow --reload-index replacement.arrow \
  --preparation-ttl-secs 300 --preparation-timeout-secs 180
```

Both flags accept 1–86400 seconds. The corresponding library `ServerOptions` fields are
`preparation_ttl` and `preparation_timeout`, positive `Duration` values up to 24 hours.
Default non-reload sessions still expose four tools; reload sessions expose nine. Timer
settings are operator configuration, never caller tool arguments. See the
[protocol details](mcp-snapshot-reload.md#candidate-retention) for status fields and limits.

## Operator workflow

1. Call `prepare_snapshot` with the current content identity and save its preparation token.
2. Poll `preparation_status`. `ready` means a host payload is retained; it has not switched
   the active snapshot. Its retention clock began at actual background readiness.
3. Explicitly commit a ready token with the captured/current identity, or cancel it.
4. When stopping, inspect `capacity_occupied`. `cancelling` records an observed stop request;
   it does not mean a parsing phase has exited. `stop_reason` distinguishes manual cancellation
   from timeout. A replacement cannot start until capacity is free.
5. For `expired`, `timed_out`, `cancelled` or `failed`, search/status can still inspect the
   old generation. Start a new preparation when capacity is free; the previous token then
   becomes unknown because there is only one retained status record.

A `timed_out` commit returns `preparation_timeout`; an expired candidate returns
`preparation_expired`, after matching identity checks. A stale baseline returns
`snapshot_mismatch`. None of these failures switches code. Ready candidates already accepted
for commit are outside ready retention; a committed generation cannot be cancelled.

The worker wakes every 100ms while a preparation slot is occupied, so housekeeping does not
need a new tool call. With no live task/candidate it blocks on the request channel. Housekeeping
cannot interrupt an active inference/commit, and stop checkpoints cannot preempt a single
parse/text phase. Releasing Rust payload ownership also does not promise immediate RSS
reduction. These controls are not a hard deadline, hard memory cap or production SLA.

## Acceptance coverage

| Scenario | Verification |
|---|---|
| Ready TTL exact boundary and delayed first poll | Virtual monotonic timestamps; weak shared-code reference becomes unupgradeable after reclamation. |
| Idle expiry with no further tool call | Real stdio server emits one expiry diagnostic before EOF; no polling drives cleanup. |
| Expired commit and retry | Real stdio preserves old reads, rejects the commit, admits a new token, then commits successfully. |
| Cancel during a non-preemptible phase | Controlled host gate with the actual worker/parser; old queries keep working, repeated prepare is busy, then retry succeeds after release. |
| Deadline during a non-preemptible phase | Controlled gate spans the real worker deadline; timeout reason and occupied capacity persist until host exit; late output cannot commit. |
| Late host failure/panic | Stop reason wins over late loader error; a host panic otherwise becomes failed status with free capacity. |
| Queue saturation and abandoned queued prepare | Pause worker admission, fill all eight slots, verify busy overflow, drop one queued response, and verify only one host task starts. |
| Concurrent prepares and duplicate commits | Real stdio pipelines accept exactly one candidate and one changed transition. |
| Concurrent commit/cancel/status/search | Replies matched by RPC ID; either complete generation is allowed by actual worker admission, with coherent final status/handles. |
| Disconnect while host phase is held | Worker exits without joining that phase; test then releases the host gate. |
| Invalid limits and defaults | CLI/library reject zero/out-of-range durations before index loading; catalog/default status regression remains covered. |

The phase/admission gates are compiled only for Rust unit tests. Production has no sleep
switch or caller-controlled loader hook. The tests use tiny generated hash snapshots and
bounded waits; they are deterministic interleaving/contract checks, not a sustained traffic
benchmark. Existing stdio tests also cover resident fake-process reuse and supported CPU
FP32/FP16 retrieval. No paid API or real coding-agent task is used.

```sh
cargo test --locked -p cubeql-mcp
cargo clippy --locked -p cubeql-mcp --all-targets -- -D warnings
cargo fmt --all -- --check
```

The stack passed 45 MCP tests: 24 library tests, 11 reload/lifecycle stdio tests and 10
existing stdio tests. For the recorded development run, these commands used a source-identical
isolated workspace with compatible CubeCL `5037c0639ce3b1205392bdbe43dcf25e2ea09e29` (0.11).
The user's newer sibling was not modified; this is not a dependency migration. Source hashes
and command logs are retained in the local handoff workspace.

Prior [27,289-chunk timing evidence](../benchmarks/retrieval/mcp-background-2026-11-30-041159a/README.md)
is preserved at its recorded source revision. It was not rerun for this lifecycle stack and
does not establish the new controls' production latency/memory behavior. No new performance,
quality, held-out or token-benefit result is claimed. Independent human review remains
deferred in backlog; relevance tuning remains deferred.

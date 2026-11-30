# Preserved CubeCL snapshot: MCP status, reload and sampled resources

One full local run reused the original **27,289-chunk, 768-dimensional FP32 CubeCL snapshot**
and a compatible local CodeRankEmbed-256 CPU encoder. Three metadata-only changed-snapshot
switches completed. No documents were encoded, no source/labels were edited, and no relevance
or coding-agent result was produced. Independent human review remains deferred.

The measured MCP source is `dc05087`; exact binary, helper, model/profile and producer receipts
are retained. Native inputs used CubeCL `5037c0639ce3b1205392bdbe43dcf25e2ea09e29` (0.11) in an
isolated sibling layout. The user's current CubeCL checkout had a newer incompatible feature
layout and local modifications; it was not reset or edited. The recorded export/overlay hashes
identify the compiled sources. They are not a hermetic build attestation.

## Observed cost

| Switch | Read/hash/parse/config | Resident preparation | Text/symbol tables | Total worker execution |
| --- | ---: | ---: | ---: | ---: |
| Original → marked | 3,183.35 ms | 126.27 ms | 3,551.99 ms | 6,878.86 ms |
| Marked → original | 1,892.77 ms | 106.63 ms | 2,745.09 ms | 4,759.22 ms |
| Original → marked | 2,741.82 ms | 140.54 ms | 5,056.10 ms | 7,955.76 ms |

The total also includes owner replacement/release and orchestration between phase timers.
Actual probe queue waits ranged **4,704.31–8,018.85 ms**. Status execution itself took about
0.10 ms, but it shares the worker queue. The first group's semantic probe ran before status,
and the third group's semantic probe ran before symbol search: admission order is not
necessarily client send order. Queue time includes preceding probes as well as reload work.
All probes observed the newly committed snapshot, with unchanged shape and embedding config.

MCP initialization took **22,749.14 ms** of client-observed time; the ready trace reports
22,668.88 ms of worker startup, including 13,862.26 ms of provider startup. Provider startup
includes Python/import/model work; it is not the same boundary as the encoder's model-load
timer. The standalone repack command took 13,548 ms before MCP sampling began.

These are three consecutive switches in one session, not independent samples, a P95, an SLA,
or a controlled comparison with the earlier two-chunk fixture. The 50 ms probe dispatch gap
also delays observing replies; use the raw worker timers for server phases. Observer overhead,
cache/allocator effects, system load and thermal state were not isolated.

## Resource observations

- **507 samples** recorded visible MCP descendants, including the encoder and a nested child.
- Maximum observed summed RSS: **1,625,096,192 bytes ≈ 1.5135 GiB**.
- At that sample: MCP parent 669,581,312 bytes; encoder 939,425,792 bytes; nested child
  16,089,088 bytes. These are concurrent RSS observations, not private allocations.
- The nominal interval was 50 ms. Actual gaps were 69.91–168.82 ms, median 83.58 ms, including
  process enumeration/scheduling overhead.
- Independent encoder logs show **one PID, one ready event and four query encodings** across
  warmup and the three switches, with zero document-encoding events. The encoder's cumulative
  self-reported peak RSS at first/last query was 1,473,560,576 bytes in both observations.

Summed RSS can double-count shared pages and miss short-lived/reparented processes or peaks
between samples. It is not physical/private memory or an exact peak. The cumulative encoder
high-water mark must not be added to a non-concurrent parent sample. The time series covers
startup and switching but does not independently attribute its maximum to one particular
allocation phase. The Python measurement process and pre-run repack helper are outside the
sampled tree. The 6 GiB sampled guard was not reached; this does not establish a hard memory cap.
Hardware/runtime: Apple M1, eight logical CPUs, macOS 15.5 arm64, Python 3.14.6.

## Identity and validity

The preserved input SHA-256 is
`b162e27c1155c4c3983bffd226e77f5e3a75610e47eb76ce447e16338d7a40bb`, unchanged before/after.
The source has 99,489,234 bytes; the marked candidate has 99,489,362 bytes. The native repacker
validated both IPCs and established exact columns/chunks/configuration/precision and metadata
preservation apart from `cubeql.profile.repacked`. Its serialized-payload BLAKE3, excluding
only that marker, matches for both. This forces real changed-ID reload preparation with no
new vectors, source edits, labels, weights or retrieval-budget changes.

Before launch, the [measurement plan](experiment.json) fixed three switches, 180-second
command/group timeouts, 50 ms nominal sampling, a 50 ms dispatch gap and the 6 GiB sampled
summed-RSS guard. All original artifacts and the preliminary small Hash lifecycle run remain
separate. No settings or labels were changed to improve the outcome. The source snapshot,
large generated Arrow assets, models and binaries remain local, with explicit checksums.

## Decision

Keep this as the operational baseline. Parsing and host text-table construction dominate the
observed pauses; resident preparation is much smaller. This gives a concrete direction for a
future preparation/switch architecture experiment. No production pause target was predeclared,
and there is no controlled optimization result, so this stack adds no optimization or default
ranking change. Current explicit reload can block searches/status for several seconds on this
workload. A production low-pause claim would need a defined target and a separate experiment.

## Reproduce and verify

See [the scale-profile recipe](../../../docs/mcp-scale-profile.md) for compatible-dependency
layout, commands, exact timing boundaries, sampler behavior and failure retention. Existing
output directories are never reused. A fresh source/model/binary condition needs its own run
and declarations. This report reuses a locally preserved snapshot; it does not distribute the
large external assets. Historical machine paths are provenance, not portable commands.

```sh
python3 -B benchmarks/retrieval/mcp-scale-2026-11-29-dc05087/verify.py
```

The standard-library verifier extracts nothing, loads no model and executes no archived code.
It checks 58 archived members, exact included/excluded stage-manifest partitions, input/producer
identity receipts, raw JSON-RPC/structured-text agreement, status/switch IDs, actual worker
queue/phase records, all RSS arithmetic/ancestry/maxima, sample gaps and independent encoder
PID/load/query counts. Large Arrow payload equivalence requires the retained assets and native
repacker; the verifier checks their receipts, not their excluded bytes. Checksums detect changes
and establish consistency; they do not attest all runtime behavior or model training provenance.

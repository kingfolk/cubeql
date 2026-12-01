# Saved 27,289-chunk background preparation comparison

The new background path kept the old generation available during parsing/text preparation,
then committed in **117–144ms of retrieval-worker execution** across three observed switches.
The same binary's synchronous reload occupied that worker for **4.57–4.70s** per switch.
All three prepared commits met the declared <500ms target for this run. This is a fixed-order,
same-payload lifecycle observation, not a production percentile, SLA, isolated causal speedup,
changed-source benchmark or retrieval-quality result.

| Observation | Synchronous arm | Background arm |
|---|---:|---:|
| Switch 1 worker ms | 4697.733 | 143.664 |
| Switch 2 worker ms | 4593.393 | 117.237 |
| Switch 3 worker ms | 4569.411 | 119.016 |
| Prepare-to-ready/probes wall ms | Included in blocking reload | 5310.395 / 5127.271 / 5094.927 |
| Maximum observed summed process RSS bytes | 1,572,274,176 | 1,573,437,440 |
| RSS samples | 329 | 329 |
| Actual sample gap min/median/max ms | 69.14 / 79.38 / 117.05 | 68.97 / 79.26 / 115.62 |

Background preparation included **170 successful old-generation searches** in 85 polling
batches (85 symbol + 85 semantic). All retained the old content identity and exact fixed-query
rows/scores until explicit commit. Preparation search client wall times were 1.00–106.85ms;
actual worker queue times were 0.004–97.10ms. Status polling itself could queue up to 101.86ms.
These concurrent probes add CPU work compared with the synchronous arm; fixed order, cache,
sampler overhead, CPU scheduling and three non-independent cycles limit comparisons.
The full background arm's approximate preparation-window sampled maxima are retained in
observations.json; they are not precise allocation-phase peaks.

Memory is sampled summed per-process RSS over MCP and recursive descendants. It may count
shared pages repeatedly and miss transients; it is neither physical/private memory nor an
exact peak. Both observed maxima are about 1.47 GiB and establish no memory reduction. The
50ms nominal sampler produced roughly 69–117ms actual gaps; the 6 GiB sampled abort guard was
not reached and is not a hard cap. Encoder cumulative high-water marks were about 1.51 GiB
and must not be added to nonconcurrent sampled parent RSS.

## Fixed inputs and execution

- MCP source: `041159a2ec0a722b7f28e168c7897245625255de`, depending on prebuilt text
  snapshot `2938b61`. Source-identical isolated build over base `272d8ae`; compiled overlays
  and exact hashes are archived. CubeCL pinned to `5037c0639ce3b1205392bdbe43dcf25e2ea09e29`
  (0.11); the user's newer sibling checkout was preserved. No dependency migration claim.
- Original Arrow SHA-256: `b162e27c1155c4c3983bffd226e77f5e3a75610e47eb76ce447e16338d7a40bb`.
  27,289 chunks, 768 dimensions, FP32. It is the original retained CodeRank fixed-development
  snapshot, with unchanged source/vectors; it was not re-encoded.
- Candidate SHA-256: `2f2f0b370a51308c13ba17b7215ea7e44a75be03c8d61dea710416731eaadf18`.
  The existing native same-payload repack receipt was reused. Only reserved schema metadata
  differs; content IDs differ. Input/model/binary/producer hashes were unchanged before/after.
- CodeRank max_tokens=256, FP32 CPU, saved exact embedding contract. Query
  `TriviallyUnrollable`, top_k=1, candidate_k=100. macOS 15.5 arm64, Apple M1, eight logical CPUs;
  sampler Python 3.14.6. No default strategy, relevance label or ranking parameter changed.
- Fresh process per arm; synchronous first, then background. Three alternating switches each;
  180s request/preparation phase deadline, 100ms poll gap after replies, 50ms switch/probe gap.
  Concurrent RMCP admission can reorder probes, so both complete generations are permitted
  during a switch; final serial status must observe the committed identity.
- Two encoder PIDs, exactly one ready/load event each. Synchronous: four query encodes;
  background: 89 query encodes. Total 93 queries, **zero document encodes**. No model reload
  inside either session; the distinct arm processes intentionally load separately.

No full64 quality rerun, independent human review, held-out validation, real agent trial,
paid model/API call or token-benefit test occurred. Independent review stays deferred in
backlog. Results here do not justify fusion tuning or general relevance conclusions.

## Evidence, failures and verification

`evidence.tar.gz` contains 84 regular members: raw RPC/process memory for the passed small
pilot and full comparison, the first small failure, source overlays, producers, native
receipt, model/encoder fingerprints and logged encoder events. `evidence-members.json` and
`SHA256SUMS` describe exact bytes. Large full-run Arrow copies, original/candidate assets,
model weights, binaries and third-party runtimes are excluded explicitly; large assets remain
local. The recorded native receipt does not let the standalone verifier recompute excluded
payload bytes; retain the Arrow files and helper for that check.

The first small attempt failed because the general MCP helper treated `error:null` in a
preparation status as an error; the field became `failure`. It also used an empty-hit pilot
query. Raw failure and original hashes are retained, but its complete historical runner and
binary source were not archived. A new small run with a declared nonempty fixture query
passed before the one full run. No full failure was discarded. A sandbox denial of process
visibility occurred before the first small output/server creation; required escalation then
allowed sampling. This was environment setup, not a performance result.

```sh
python3 -B benchmarks/retrieval/mcp-background-2026-11-30-041159a/verify.py
```

The standard-library verifier does not extract files, execute archived code, launch a model
or rerun measurements. It cross-checks inventories/manifests/exclusions, exact build/producers,
raw RPC projections, old/committed identities, rows/scores, worker times, sampled PID ancestry,
RSS sums/maxima/gaps, failed-run preservation and one encoder lifetime per arm. Checksums prove
internal byte consistency, not an independent runtime or training attestation.

See [measurement protocol](../../../docs/mcp-background-profile.md) and
[raw observations](observations.json) for limits and reproduction inputs. The earlier
[blocking reload profile](../mcp-scale-2026-11-29-dc05087/README.md) remains unchanged; different
run conditions prohibit treating its timings as the controlled baseline for this result.

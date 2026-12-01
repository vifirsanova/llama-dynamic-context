# Anchors-only protocol v1

Recipe: `anchors-llm-extraction-only-v1`. Entry points: `include/contextlab/anchors.hpp`, `src/anchors.cpp`, `src/anchor_report.cpp`, `src/anchor_ui.cpp`; UI: `web/anchors.html`. External proposal ingestion is an explicit API in `AnchorStore`; it never invokes the rule fact extractor.

## Isolation and four model pairs

Two fixed Q4 GGUF models, four extractor→answerer pairs, two shared controls per answerer. No reward head, HH split preparation, gate update, mask ablation, KV policy, oracle or agent-selected retrieval is called by this runner. The old native experiment runner remains separate and rejects this recipe, and vice versa. A normal anchors launcher executes only anchors' string/metadata/statistics unit suite, not the legacy toy learner tests.

The extractor gets a fixed system instruction with non-benchmark few-shot examples plus JSON-encoded **one historical user message**. It receives no final query, annotations, future turns, assistant messages or previous memory. Every historical user turn is eligible, including neutral messages. The query is used only later by deterministic retrieval/answer assembly. Gold is used only after extraction for key/value metrics and after generation for the lexical answer rubric.

Both extractors finish before the answer phase. Runtime lifetimes do not overlap: the pinned runtime uses process-global scheduler/attention callbacks. Retrieval uses the currently loaded **answering** model, not another live extractor.

## Output and provenance contract

```json
{"anchors":[{"key":"residence.city","value":"Vienna","quote":"I live in Vienna."}]}
```

Allowed keys: `pet.dog.name`, `pet.cat.name`, `programming.language`, `residence.city`, `color.favorite`, `diet.allergy`, `user.name`, `accessibility.requirement`.

- Strict JSON object with exactly one `anchors` array, at most eight items; duplicate JSON fields, extra envelope fields, code fences and trailing prose are errors. No repair, hidden retry, grammar-constrained decoding or rule extraction fallback.
- An item has exactly three string fields. Valid items in an otherwise structurally mixed array are validated individually; wrong envelope or duplicate fields yields no proposals.
- Key must be supported. Value is nonempty, trimmed, ≤160 bytes. Quote is nonempty, trimmed, ≤1024 bytes, exactly matches one unique substring of the source user message and contains exactly one occurrence of the copied value. Values are not translated or normalized to pass validation.
- Code assigns the source turn, byte range, relation name, ID, timestamp and lifecycle. Turn indices count original user **and assistant** history entries; byte offsets are zero-based, end-exclusive in the original UTF-8 message.
- This proves a copied source location, **not entailment, speaker intent or truth**. For example, if the LLM proposes a copied hypothetical as a fact, it can be accepted structurally and then score as a false positive. No hidden rule grammar removes that semantic error.
- Raw token IDs are retained; decoded text follows the existing runtime's UTF-8 sanitization. Accepted/rejected proposals and parse errors remain inspectable.

## Deterministic lifecycle

Within a source, candidate facts and explicit retraction events are ordered by source offsets, with stable key/ID tie-breaking. The latest accepted value supersedes only the same key. Conflicting same-key values at the identical source position are rejected; duplicate proposals are visible rejections. Ingestion across turns is chronological; exact final-turn replay is idempotent, conflicting or older replay is refused.

Retraction recognition is the unchanged conservative EN/RU grammar for favorite color and dog/cat names. Hypothetical/quoted/question-like sentences are excluded **only from that controller's retraction recognition**, as before. The LLM does not issue delete/update actions. Proposals overlapping a recognized forget sentence are rejected. Logical retraction runs even when extraction output is malformed and supplies no candidates.

Superseded/retracted records remain for audit until capacity eviction. Capacity eviction prefers inactive records, otherwise the oldest. This is not secure erasure. Recent history can still contain a retracted statement; the inherited assembler does not purge historical dialogue. Rule-control extraction/lifecycle/metrics are byte-identical to the base implementation on all 16 fixed cases in metadata-only regression.

## Retrieval and answering

The inherited intent/lexical shortlist, candidate cap, frozen last-token normalized embeddings, CUDA dot product and ranking are shared by rule and LLM anchor conditions for the same answerer. This is not a trained embedding retriever. The inherited assembler quotes original user evidence, deduplicates source turn/quote, inserts recent whole messages, and logs anchors that fail the prompt cap. It does not inject a model-written fact paraphrase.

Defaults: context 1280; extractor prompt cap 960/output cap 256; answer prompt cap 256/output cap 32; greedy, shared seed 17. No source is silently truncated to fit extraction. The recent/rule controls are **new generations in this series**, not numerical rows imported from an older run.

## Caching, durable saves and resume

Raw cache keys are SHA-256 of extractor ID, seed and exact user text. Each artifact additionally binds the full recipe/config/source/case/build/GPU execution fingerprint and a payload checksum. Reuse across cases and answerers is intentional. The default suite has 51 user-turn occurrences in 16 cases but 20 distinct source messages: 40 actual extraction generations across two models, 32 case stores, 128 answers across eight conditions.

Snapshots are reconstructed from raw outputs and original user bytes. Reports/restarts verify checksums, expected keys, conditions, seeds, input/source hashes, parser outputs, provenance replay, lexical scores and positive CUDA audits; unknown JSON artifacts in scientific subdirectories are refused. Reports never regenerate answers. Fingerprint mismatch refuses reuse; no automatic migration from older CPU/native/CUDA runs. Checksums detect corruption, not adversarial cryptographic authenticity.

Each complete generation/answer is written atomically before a deliberate stop budget can fire. A signal/time/resource guard may interrupt an in-flight call; only that unfinished call needs recomputation. New snapshots and outputs are not allowed to overwrite existing incompatible artifacts. Resource and thermal records are per invocation; model load costs are separate events. The worker runs under a single-writer lock, including UI-vs-CLI exclusion.

## Costs and statistics

- `actual_unique_extraction_cost`: sum of measured walls/tokens over actual persisted raw cache entries, once per extractor/seed/text.
- Per-history logical extraction: sum of referenced raw source-call costs, even if those same calls also serve another case/answerer. This is a counterfactual no-cross-case-cache accounting convention, not additional GPU execution.
- `answer_stage_seconds`: rules if applicable, store loading, retrieval, assembly and generation. `logical_end_to_end_seconds` adds that history's LLM extraction once; rule extraction is already inside its answer stage.
- Embedding cache hits/tokens/times are explicit. Fixed ordering and shared warm caches prevent a controlled standalone latency comparison. Sampled NVML device-wide used memory is not exclusive per-model VRAM or an exact device peak. Endpoint temperature is not a thermal maximum.
- Per-condition lexical quality: average case/seed values within each named group, then equal-weight groups. Row-micro success is separate. Active-fact precision/recall match key plus case-insensitive value; this is not full semantic/source-entailment annotation.
- Pair only the same answerer, case ID and seed. Compute casewise success differences, average within groups, then percentile bootstrap over group deltas (500 draws, RNG seed 42). All within-answerer condition contrasts are descriptive and uncorrected for multiple testing. Partial intersections are labeled.
- Multiple stochastic seeds may be configured if at least one stage samples, but averaging remains within groups. Fully greedy multi-seed duplication is rejected. Fourteen operational clusters in this hand-built suite are not fourteen independent experimental replications.
- False personalization uses only irrelevant-case forbidden-term checks. Update/abstention metrics use their corresponding categories. No human ratings are generated.

## Acceptance boundary

`validation/anchors-v1/summary.json` distinguishes compilation, CPU mathematical/reference units, string/provenance/replay/statistical fixtures, mocked browser checks, tokenizer-only sizing and negative no-device checks. **No new-series model inference, native HTTP/GPU end-to-end, thermal run or GPU interruption/resume acceptance has been executed in the development sandbox.** Those require the user's actual CUDA machine; start with `anchors-smoke` and the optional isolated stop/resume check in `START_ANCHORS_RU.md`.

# LongMemEval general evidence v1 — frozen protocol / implementation notes

Recipe: `longmemeval-general-evidence-v1`. Primary entry: `START_LONGMEM_RU.md`. This is a new, untrained, extraction-only memory study, not the historical eight-key diagnostic, native BT/Bernoulli study, Transformers LoRA/ST or an autonomous memory-agent reproduction.

## Assets and alignment

- Qwen2.5-0.5B-Instruct GGUF Q4_K_M, revision `9217f5db79a29953eb74d5343926648285ec7e67`; 491400032 bytes; SHA256 `74a4da8c9fdbcd15bd1f6d01d621410d31c6fc00986f5eb687824e7b93d7a9db`. Apache-2.0 model distribution.
- Cleaned LongMemEval S, revision `98d7416c24c778c2fee6e6f3006e7a073259d48f`; 277383467 bytes; SHA256 `d6f21ea9d60a0d56f34a05b609c79c88a451d2ae03597821ea3d5a9678c3a442`. Dataset card declares MIT; source dialogues/filler have additional provenance (including ShareGPT/UltraChat). Download raw assets separately and check downstream redistribution/privacy terms rather than assuming a universal code licence.
- llama.cpp `63412d8737b3efa30748dd79ceb2c93487e19f2b`; tar SHA256 `2face22c0b5a3cacd1950c27f68d43506031b3ff1e4a09846dedd6eca54ed603` plus shipped scheduler/CUDA patches.

Streaming parser verifies 500 questions and session/date alignment. Source occurrences have unique positional IDs even when a session ID repeats: the pinned S has 13 within-question duplicated session IDs with identical contents and differing timestamps. They are preserved, not silently collapsed; inconsistent content under one repeated ID is rejected. No answer evidence session is absent. Oracle-short selects all session occurrences whose session ID is in `answer_session_ids` from the **same S question**. No independently downloaded oracle file or natural-short dataset is claimed.

Metadata grouping takes connected components over shared evidence-session IDs; sorted group SHA gives deterministic whole-group dev allocation of 50 QA and 450 test. The 500 QA form 495 such groups. Shared filler is not an independent evidence group and can still induce dependence. No model outcomes enter splitting or oracle-fit eligibility. Full-S and oracle-short questions/golds/dates are identical by construction; their histories differ by evidence filtering, not length alone.

## Query-independent extraction and controller

For **both user and assistant turns**, split source text into UTF-8-safe ≤2048-byte chunks with ≤128-byte overlap. Recursively split further when the actual formatted Qwen prompt exceeds 1536 tokens; every source byte remains covered. No silent source truncation, repair, grammar decoding, retry, rule fallback or query-conditioned extraction.

Input is JSON with exactly `source_role` and `text`. Static few-shot prompt requests ≤8 arbitrary `key/value/quote` proposals, explicitly not controller actions. Free-form subject.attribute keys remove the historical eight-relation restriction. Output uses strict single-root `anchors` array JSON; duplicate JSON fields, extra root fields, fences and trailing prose are rejected. Malformed proposals are retained as visible validation failures.

Accepted string limits: key160/value512/quote2048 bytes, trimmed; quote must be a unique exact substring in the **current extractor chunk and original turn**, with a unique copied value. These are provenance checks, **not semantic truth/entailment checks**. Source role/session/date/turn/byte spans are assigned by code, not trusted from the model.

Record slot is `role / normalized(key)`. New values supersede exact same-slot latest records; historical versions stay retrievable for temporal questions. Key aliases and multi-valued semantics are not resolved reliably by this exact-slot controller. A deliberately narrow deterministic user-command grammar supports English `forget`, `please forget`, `do not remember`, `don't remember` prefixes and an exact copied value ≥3 bytes in that clause. Matching user records become `retracted`, retain provenance, and are excluded from retrieval. First-person statements such as “I don't remember Paris” are not commands. This is not arbitrary semantic retraction, secure erasure or unlearning. Command spans / matching forget-values are not newly ingested as facts. Capacity4096: evict non-latest before oldest latest; log evictions. Historical raw sources remain on disk.

One raw generation is cached by recipe/model/seed/extraction config/role/chunk/prompt hash in a run-specific fingerprint namespace. Histories and the four conditions reuse it. Logical occurrence costs are reported separately from actual unique generations. Overlapping/repeated identical proposals do not count as new facts.

## Retrieval, packing and actual token accounting

Baseline sees no store. Memory: deterministic token-overlap shortlist48; Qwen last-token L2 embeddings (≤128 input tokens), CUDA cosine dot, score = cosine +0.15×lexical; top12 candidates. Exclude retracted records, retain explicit `latest/superseded` tags. Embedding cache is keyed by model, numerical identity, token cap and exact document text. It is not a trained sentence-embedding model.

Both answerers have the same Qwen/system instruction/greedy seed17 and **shared ceiling16384**, with context20480 and answer cap128. Baseline includes the full variant when its exact formatted prompt fits; otherwise packs a contiguous recent suffix. Memory uses ≤2048 fact tokens and ≤12288 recent tokens, within that same total cap. Actual prompts are not matched in length. A too-large final source may contribute an exact UTF-8 suffix, explicitly marked partial. Current question is never silently truncated. Full variant token count is measured by tokenization only; long S is never decoded as an unsupported full-context input.

Artifacts contain actual messages, formatted-prompt hash, prompt/generated token counts, complete/partial retained sources, selected facts and source-turn evidence coverage. `has_answer` is used **after** selection to score source hits; it is not serialized into model messages. A hit on any quote from an answer-bearing turn is only source coverage, not proof the answer span survived or was used correctly.

Four answer orders use a deterministic question-hash rotation. Shared warm caches, sequential order and unequal prompts preclude a controlled speed/VRAM-superiority claim. Logical E2E = answer-stage wall + replayed extraction occurrence wall; it is not a second set of actual calls. Main per-invocation wall stops before CPU report/bundle finalization; downloads/preparation/reporting have separate practical overhead.

## Scoring and planned comparisons

Local English normalization: ASCII case folding, alphanumeric/Unicode-byte tokens, remove English a/an/the. EM compares normalized strings; multiset token F1 is 2×overlap/(prediction tokens + gold tokens). Empty predictions are not credited. A fixed lexical phrase list detects refusal; report separately on `_abs` and answerable items. These imperfect diagnostics **are not official LongMemEval GPT-4o judging**, semantic QA accuracy, human usefulness or calibrated abstention.

Primary analysis uses held-out test QA with all four outputs and oracle-short baseline fitting the common cap (436 potential test QA; all500 data are still run/reported). Average within evidence-session group, then equal-weight groups. Three planned token-F1 contrasts: memory−baseline on oracle-short; memory−baseline on long; interaction = deltaLong−deltaShort. 2000 percentile bootstrap group draws/seed42; 10000 paired sign flips with Monte Carlo +1 correction; Holm over those three tests. Intervals are descriptive; dependence/public benchmark/metric limitations and finite power remain. All available/dev/test and by-question-type summaries expose exclusions rather than hide failed/overflow cases. Do not tune until the hypothesised interaction appears.

## Durability, integrity, export

`run_longmem` validates pinned config and (except `prepare`) strict CUDA identity **before creating scientific output**. Fingerprint includes config, owned C++/patch sources, numerical build and llama pin; manifest additionally records GPU execution identity. Existing outputs require explicit resume and matching identity. Per-output JSON envelopes hash canonical ordered JSON. Stores are replayed from exact sources and raw-parser outputs; answer scores, prompt assembly, source-retention and recorded positive CUDA audits are rechecked before reporting. Self-consistency checks are not cryptographic run authenticity or independent profiling.

`RESULTS_FOR_ASSISTANT.md` is written after Runtime destruction on complete/safe pause/handled failure. It contains readable results plus gzip UTF-8 JSONL/base64, compressed SHA256 and per-native-file SHA256/bytes. Typed trees O/A/S/N/R preserve object order, arrays, primitives and UTF-8 strings; content-addressed string chunks reduce repeated histories/prompts. File codecs restore canonical indent2 JSON, canonical JSONL or exact text. Import rejects foreign/unsafe paths, nonempty destinations, checksum/CRC/count mismatches. No weights, duplicate raw corpus JSON/HTML or regenerable vectors; embedding audit inventory remains. Frozen selected transformed histories/labels, raw/stores/answers/preflight/events/config/source hashes/reports are included. Vector-free offline report regeneration preserves the recorded inventory. Abrupt kill/power/disk failure can prevent finalization; resume or manually run bundle after fixing resources.

## Sources

Di Wu et al., *LongMemEval: Benchmarking Chat Assistants on Long-Term Interactive Memory*, ICLR2025: https://arxiv.org/abs/2410.10813 ; https://github.com/xiaowu0162/LongMemEval ; cleaned release: https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned .

*Qwen2.5 Technical Report*: https://arxiv.org/abs/2412.15115 ; 0.5B-specific config: https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/blob/main/config.json . Family-wide larger-model context/quality numbers are not assigned to this Q4 0.5B model.

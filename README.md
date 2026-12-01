# Dynamic context management for LLMs

*...because humans don't hit 'context limit exceeded'*

This is a **standalone fork of llama.cpp** and a **native C++/CUDA research workbench** for long-running conversations with small local language models.

The project started with a practical question: can a model keep generating when its KV cache fills up? It now studies the harder question: **which information should survive, how should it be stored, and can the model actually use it later?**

The repository follows four stages of that investigation:

```text
Random KV trimming → Attention-score selection → Rule / LLM anchors → LongMemEval
    keep decoding       choose what to keep       preserve evidence    test long-term access
```

**Current experiment:** a frozen **Qwen2.5-0.5B-Instruct Q4_K_M**, used first as an extractor and then as an answerer, compared with the same model without an external memory store. No training, larger answerer, or cloud model is involved in this experiment.

**Preliminary finding:** on 60 answerable held-out questions from the paused run, memory increased evidence-source coverage from **13.3% to 38.3% (+25 percentage points)** while using an **18.4% shorter answer prompt**. This is a source-access result; an improvement in final QA quality has not yet been established.

[Quick Start](#quick-start) · [Core Modifications](#core-modifications) · [LongMemEval](#longmemeval) · [Preliminary Results](#preliminary-results) · [Original Examples](#original-fork-examples) · [Reproducibility](#reproducibility-and-validation)

## Core Modifications

### 1. Continuous KV-cache trimming

The original fork adds position-to-token tracking, occupied-cell inspection, percentage-based random eviction, and a generation loop that continues after trimming.

**Original implementation:**
- [`examples/random-trimming/random-trimming.cpp`](examples/random-trimming/random-trimming.cpp) — interactive generation with continuous trimming.
- [`src/llama-kv-cache.cpp`](src/llama-kv-cache.cpp) — modified KV-cache implementation.
- [`logs/random-trimming-output.txt`](logs/random-trimming-output.txt) — recorded conversation and cache operations.

```text
Standard fixed-window flow:
[prompt] → [generate] → [context full] → [stop or rebuild context]

Original trimming flow:
[prompt] → [generate] → [trim occupied KV cells] → [continue]
```

Random eviction samples positions without a semantic relevance model. Being able to continue decoding is useful, but it does not by itself establish that names, corrections, plans, or relationships were preserved.

### 2. Attention-score selection and learned gates

The native workbench extends the investigation with raw-attention selection, physical KV removal/compaction, and query–key block gates applied **before softmax**.

**Implemented components:**
- Positive raw-score aggregation and protected-token regions.
- Q/K feature pooling and a small learned gate.
- Random-gate, self-distillation, reward-based, hard-additive, and soft-mask controls.
- A frozen GGUF backbone with a trainable **Bradley–Terry reward head**.
- **Bernoulli score-function** gate training with budget regularization.

The native learner is an adaptation of the earlier Transformers prototype. The latter used a **LoRA reward backbone and Gumbel/straight-through training**; the two implementations are not interchangeable experimental conditions.

See [`METHODS.md`](contextlab_cpp/docs/METHODS.md) and the implementation [crosswalk](contextlab_cpp/docs/CROSSWALK.md).

### 3. Evidence-backed anchors

Instead of retaining a token solely because it was recently attended to, the memory pipeline stores an assertion together with its source.

```text
Historical source → Extract key / value / quote → Validate copied spans
                  → Versioned memory store → Retrieve → Pack evidence + recent history
                  → Generate an answer
```

**Memory features:**
- Original quotes, source roles, turn IDs, byte spans, and timestamps.
- Latest, superseded, and retracted records with inspectable history.
- Deterministic retrieval and prompt assembly.
- Separate extraction, storage, retrieval, and answering diagnostics.
- Raw outputs and rejected proposals retained for inspection.

An exact quote establishes where text came from. It does not automatically establish that the extracted relationship is correct or that the final answer used it correctly.

### 4. General-evidence LongMemEval

The current study expands beyond the earlier eight-key diagnostic schema. The extractor can propose free-form `subject.attribute` keys from **both user and assistant messages**; source attribution and lifecycle management remain in code.

**Main source files:**

| Component | Implementation |
|---|---|
| Model runtime and CUDA audit | [`runtime.cpp`](contextlab_cpp/src/runtime.cpp), [`cuda.cu`](contextlab_cpp/src/cuda.cu) |
| Anchor storage and retrieval | [`memory.cpp`](contextlab_cpp/src/memory.cpp) |
| Earlier four-pair anchors runner | [`anchors.cpp`](contextlab_cpp/src/anchors.cpp) |
| LongMemEval data and preparation | [`longmem_data.cpp`](contextlab_cpp/src/longmem_data.cpp) |
| General evidence and validation | [`longmem_core.cpp`](contextlab_cpp/src/longmem_core.cpp) |
| Four-condition experiment | [`longmem.cpp`](contextlab_cpp/src/longmem.cpp) |
| Reports and result export | [`longmem_report.cpp`](contextlab_cpp/src/longmem_report.cpp), [`result_bundle.cpp`](contextlab_cpp/src/result_bundle.cpp) |
| Tokenizer-only workload sizing | [`longmem_size.cpp`](contextlab_cpp/src/longmem_size.cpp) |
| Offline verification of published results | [`verify_longmem_observed.cpp`](tools/verify_longmem_observed.cpp) |

## Project Structure

The original fork and the newer experimental workbench live side by side:

```text
llama-dynamic-context/
├── src/, ggml/, include/, common/   # Original modified llama.cpp tree
├── examples/
│   ├── random-trimming/            # Original continuous-trimming chat
│   └── command-inference/          # English-to-Linux-command example
├── logs/                           # Historical fork conversation logs
├── run.sh                          # Entry point for the native workbench
├── contextlab_cpp/
│   ├── src/, include/, patches/     # C++17 / CUDA implementation
│   ├── configs/                    # Frozen experiment profiles
│   ├── tests/                      # Unit and reference suites
│   ├── web/                        # Three native-backed web interfaces
│   ├── docs/                       # Methods, CUDA notes, validation boundaries
│   ├── validation/                 # Selected historical validation evidence
│   ├── third_party/, vendor/       # Headers, licenses, dependency locks
│   └── results/                    # Generated locally; excluded from commits
├── observed_results/
│   ├── anchors-ce93ce38d947/        # Earlier small diagnostic experiment
│   └── longmem-b26536e3d9dd/        # Paused LongMemEval export and analysis
└── tools/                          # Delivery checks and offline CSV verification
```

The native workbench builds its own **pinned llama.cpp dependency**. It does not patch or replace the original root-level `src/`, `ggml/`, `examples/`, or `CMakeLists.txt`. Root-level CMake still builds the historical fork; `./run.sh` builds the newer workbench.

## Quick Start

### Requirements

- Linux and a working NVIDIA driver.
- **CUDA Toolkit 12+**, including `nvcc` and cuBLAS, with a compatible host compiler.
- C++17, CMake 3.24+, zlib development headers, and standard build/download tools.
- Disk space for model/data caches, compilation, and potentially large raw result bundles.

The target user setup is **Intel i9 + RTX 4070**; the default CUDA architecture is **89**. Exact host CPU model, RAM, and OS configuration are not assumed. `nvidia-smi` confirms a driver, not the presence of the CUDA compiler.

```bash
git clone https://github.com/vifirsanova/llama-dynamic-context.git
cd llama-dynamic-context
chmod +x run.sh contextlab_cpp/run.sh tools/*.sh

./run.sh help
nvcc --version

# Build / inspect the frozen LongMemEval setup; these use the CUDA toolchain.
# Planning itself does not perform model inference.
./run.sh longmem-plan
./run.sh longmem-doctor

# Isolated hardware smoke run: stop after 10 newly saved model outputs.
./run.sh longmem-smoke --stop-after-items 10
# Exit code 2 means a safe pause; resume the same smoke output if desired:
./run.sh longmem-smoke --resume

# Main 500-question configuration: pilot, then further compute sessions.
./run.sh longmem-pilot
./run.sh longmem --resume
```

**Running `./run.sh` without arguments starts `longmem`.** Use `help` to inspect commands without starting the benchmark. The pilot stops after **100 new durable outputs**, not 100 completed questions. Use `longmem-pilot --resume` if the main output already exists.

The launcher checks/installs ordinary build dependencies, verifies pinned downloads, and builds the native binaries. It does not silently replace the GPU driver or fall back to a CPU model. On Arch Linux, CUDA Toolkit installation is an explicit opt-in:

```bash
./run.sh setup-cuda
```

Detailed setup and recovery instructions: [`START_LONGMEM_RU.md`](contextlab_cpp/START_LONGMEM_RU.md) and [`CUDA.md`](contextlab_cpp/docs/CUDA.md). Some operational guides are in Russian; the implementation methods are documented separately in English.

### Check the delivered files without a GPU

```bash
./run.sh verify-repo-update                  # Delivered snapshot SHA-256 + shell syntax
./run.sh check-observed                      # C++17 CSV / curated-gold verification
# Or combine both:
./run.sh verify-repo-update --with-observed
```

The observed-data checker needs only a C++17 compiler. It does not load model weights, use CUDA, download the dataset, run inference, or call an API judge. The snapshot checksum file describes this delivery; intentional edits require a new manifest.

## Example Usage

### Memory experiments

```bash
# Current general-evidence protocol: Qwen → memory → Qwen vs Qwen alone
./run.sh longmem --resume
./run.sh longmem --stage extract --resume
./run.sh longmem --stage answer --resume

# Earlier fixed-schema experiment: four extractor/answerer pairs
./run.sh anchors-smoke
./run.sh anchors
./run.sh anchors --resume

# Separate attention / reward / gate study
./run.sh smoke
./run.sh night
./run.sh night --resume
```

These commands select different recipes and output namespaces. An `answer`-only LongMemEval stage requires the necessary snapshots to exist already; it does not substitute an empty store or a rule extractor.

### Interactive anchor-based chat

The native chat interface also supports the earlier deterministic semantic-anchor path:

```bash
./run.sh chat --config configs/smoke.json --out results/cuda-smoke \
  --model-id smollm2-135m-q4 --mode semantic_anchors \
  --history data/example_history.json \
  --query "What is the name of my dog? Answer with the name only."
```

Configuration, history, and output paths in native commands are resolved from `contextlab_cpp/`, because its launcher changes into that directory. This chat example is separate from the frozen LongMemEval comparison.

### Web interfaces

```bash
./run.sh longmem-ui --port 8082   # General-evidence LongMemEval
./run.sh anchors-ui --port 8081   # Four-pair extractor/answerer diagnostic
./run.sh ui --port 8080           # KV / reward / gate workbench
```

The interfaces provide native-backed controls for configuration, launch/resume, pause, counters, logs, reports, and export. Open the corresponding port on the machine running the server. A standalone HTML file is not a substitute for the native backend.

Keep the UI on a trusted host or behind an authenticated reverse proxy. A per-process CSRF token is not full authentication for a public service.

## LongMemEval

### What is compared?

The current `longmemeval-general-evidence-v1` protocol holds the model fixed and varies history and memory:

| History | Qwen alone | Qwen → memory → Qwen |
|---|---|---|
| **Oracle-short** | Evidence sessions from the same S question, bounded by the prompt cap | Extracted evidence plus recent history, under the same total cap |
| **Long S** | A bounded rolling transcript suffix | Extraction over the full S history; retrieved memory plus recent history |

Oracle-short retains **whole evidence sessions**, including their other messages. It changes both history length and distractors; it is not a naturally short conversation sample. The extractor is query-independent and does not receive the final question, gold answer, `has_answer` labels, or evidence IDs. Oracle filtering is used only to construct the short condition; retrieval does not use gold labels.

Long S is available to the application, but neither method performs an unsupported full-history prefill. The measured median full-S Qwen prompt is **123,343 tokens**, far beyond the configured answer budget. The baseline therefore uses a bounded recent suffix.

### Memory pipeline

1. Split user and assistant turns into UTF-8-safe source chunks.
2. Ask the frozen Qwen model for copied `key / value / quote` proposals.
3. Validate schema, unique exact source spans, and copied values.
4. Assign role, session, date, source turn, and lifecycle metadata in code.
5. Shortlist by lexical overlap, rank with frozen Qwen embeddings and CUDA cosine similarity, and select evidence.
6. Assemble quoted records with recent conversation and ask the same Qwen model to answer.

The controller versions records by **role + normalized key**. Superseded versions remain available for historical questions; retracted records are excluded from retrieval. Exact-slot updates do not solve arbitrary key aliases or multi-valued semantics. Retraction is a deliberately narrow deterministic command grammar, not general semantic forgetting or secure deletion.

### Frozen main configuration

| Setting | Value |
|---|---:|
| Runtime context | 20,480 tokens |
| Shared answer-prompt ceiling | 16,384 tokens |
| Recent-history budget in memory condition | 12,288 tokens |
| Retrieved-memory budget | 2,048 tokens |
| Extraction input / output ceilings | 1,536 / 256 tokens |
| Initial source-chunk limit | 2,048 bytes |
| Answer generation ceiling | 128 tokens |
| Store capacity | 4,096 records |
| Retrieval shortlist / selected candidates | 48 / 12 |
| Generation | Greedy, seed 17 |

The same prompt ceiling does not imply equal actual prompt lengths. Baseline and memory are measured at their real packed lengths, including the question and chat template.

### Scale and compute budget

The pinned cleaned benchmark contains **500 QA / 495 evidence-session groups**, split into **50 dev / 450 test**, with **30 abstention questions** across the benchmark. Evidence-session groups determine the split; model outcomes do not.

A vocabulary-only sizing pass counted **226,707 unique extraction inputs** and **103,318,095 extraction input tokens** for the full protocol, plus **2,000 answer rows**. Oracle-short fits the common cap for **484/500** questions, including **436/450** potential test questions.

**Eight hours is a compute-session budget, not a promise to finish the benchmark overnight.** Progress is saved so the same frozen run can continue in later sessions. Source overlap, cache reuse, and logical per-history extraction cost are accounted for separately from actual unique generations.

Full protocol: [`LONGMEM_METHODS.md`](contextlab_cpp/docs/LONGMEM_METHODS.md). Frozen configuration: [`longmem.json`](contextlab_cpp/configs/longmem.json).

## Preliminary Results

### Paused LongMemEval run

Run fingerprint: `b26536e3d9ddf22d56a7f32fcf041223e46fcbc7a988a539de3823d25e6c1d5f`.

**Received:** 276/2,000 answers and 138/1,000 store snapshots, forming **69 complete four-condition QA**: 63 test + 6 dev. All completed questions are `single-session-user`; this is an incomplete, single-type subset of the benchmark.

The following comparison uses the **same 60 answerable test QA**:

| Long-history metric | Baseline | Memory |
|---|---:|---:|
| Full evidence-source hit | 8/60 — **13.33%** | 23/60 — **38.33%** |
| Mean actual answer prompt | 15,956.48 tokens | 13,027.67 tokens |

**Observed changes:**
- **+25 percentage points** in source coverage.
- **18.36% shorter** mean answer prompt, rounded to **18.4%**.
- **17 newly covered cases**, 2 losses, 6 covered by both, and 35 covered by neither.
- New hits in **17/52 baseline-missed cases (32.69%)**.
- Newly covered evidence turns **79–447 turns before the end of S**, median **290**.
- A shorter memory prompt in **59/60** cases, including all 17 gains.

On oracle-short, both methods already cover sources in **60/60** answerable test cases. Memory increases the mean prompt from **3,643.17 to 4,145.40 tokens (+13.79%)**. The two long-history source losses occur **47 and 51 turns** before the history end. Together, these observations motivate testing **adaptive recent/memory allocation** rather than assuming that one fixed allocation is best for every history.

### Recorded evidence example

Question `21436231` asks:

> How many largemouth bass did I catch on my fishing trip to Lake Michigan?

The annotated source contains:

> Also, I caught 12 largemouth bass on my last trip there, so you might want to consider targeting those as well.

The source is **439 turns before the end of S**. Dataset gold: **12**.

| Condition | Source hit | Answer-prompt tokens |
|---|---:|---:|
| Long baseline | 0 | 16,237 |
| Long memory | 1 | 13,019 |

This example demonstrates access to an answer-bearing **source turn** with a smaller prompt. It is not a claim that the final answer successfully recovered `12`.

### Source access, fact preservation, and answer use

The answer review separates three questions:

```text
Was the source made available? → Was the relevant fact preserved? → Was it used correctly?
```

Four non-template outputs exactly repeat complete archived user messages. For example, a long-memory output to *“What did I buy for my sister's birthday gift?”* is:

> I would love to visit the clock tower someday! Do you know if it's possible to go inside and see the clock up close?

The gold is **a yellow dress**. The output matches a user turn from a different, non-gold session. This is a verified text match, not proof of which text the external runtime actually packed or why the answerer produced it.

All **14 non-template answer rows** have individual reviews containing the question, gold, full model output, condition, and observation. All **276 local EM/F1 values** were independently recomputed from the texts against pinned public-S golds and matched the export.

**Interpretation:** improved source coverage is supported on this partial subset. Improved final QA quality is **not yet established**. Source identity is not answer-span preservation or semantic accuracy. A smaller answer prompt does not establish lower total extraction-plus-answer cost, faster execution, or lower VRAM usage.

Local token-F1 on the 63 test QA is **0.0075 / 0.0075** for short baseline/memory and **0.0081 / 0.0065** for long baseline/memory; EM is zero in every cell. These lexical diagnostics are not the official LongMemEval semantic evaluation.

[Received files and provenance](observed_results/longmem-b26536e3d9dd/README.md) · [Full case review and analysis, Russian](observed_results/longmem-b26536e3d9dd/DIAGNOSTICS_RU.md) · [Machine-readable analysis](observed_results/longmem-b26536e3d9dd/derived/deep_analysis.json)

The received CSV/JSON/HTML are byte-preserved. Full external raw extraction/store/packing payloads and the run binary were not received. Recorded CUDA audits are attributed to the export; they are not independent hardware certification.

### Earlier four-pair anchors experiment

The earlier `anchors-llm-extraction-only-v1` study used **SmolLM2-135M** and **Qwen2.5-0.5B**, both Q4, in all four extractor/answerer pairs, with recent-window and rule-anchor controls per answerer.

It contains **16 hand-built cases / 14 groups / one greedy seed**, with **40 unique extraction outputs + 32 stores + 128 answers**. Its fixed eight-key schema and local success rubric are separate from general-evidence LongMemEval.

| Answering model | Recent window | Rule anchors | Smol-extracted memory | Qwen-extracted memory |
|---|---:|---:|---:|---:|
| SmolLM2-135M | 9/16 | 9/16 | 9/16 | 9/16 |
| Qwen2.5-0.5B | 14/16 | 15/16 | 14/16 | 14/16 |

These are **diagnostic case counts**, not benchmark accuracy or independent replications. Identical totals can hide different successful cases. The received payload hashes, deterministic parsing/store replay, and recorded audits were checked offline; these data are not pooled with LongMemEval.

[Earlier results](observed_results/anchors-ce93ce38d947/RESULTS_RU.md) · [Anchors protocol](contextlab_cpp/docs/ANCHORS_METHODS.md)

## Attention and Gate Experiments

The separate native matrix includes **21 modes**, including full/recent-history controls, random and score-based KV removal, semantic/oracle anchors, random gates, two trained gate families across five budget targets, and mask ablations.

The multiplicative gate changes the attention computation itself:

```text
attention = softmax((QKᵀ ⊙ M) / sqrt(d) + causal_mask)
```

A zero multiplicative mask is not equivalent to removing a connection: zeroing a negative score can increase its probability after softmax. The hard-additive `−∞` condition is therefore tracked as a separate ablation. Current-block protection and achieved mask statistics are logged explicitly.

| Profile | Purpose |
|---|---|
| `smoke` | Small end-to-end attention/reward/gate matrix |
| `quick` | Intermediate native experiment |
| `night` | Sequential SmolLM2 and Qwen matrix with per-session resource budget |
| `qwen-night` | Qwen-only version of the native matrix |
| `reference-scale-native.json` | Original-sized HH splits in the native algorithm, not an exact LoRA/ST reproduction |

The native `night` profile uses **128/32/8** HH preference pairs for reward train/validation/evaluation and **16 gate-training prompts**. The reference-scale configuration uses **5,000/256/128** preference pairs and **1,000 gate prompts**. These settings belong to the reward/gate study; LongMemEval does not train either component.

## Original Fork Examples

The original examples remain available independently of the native workbench.

### Random Trimming

Build the historical root-level targets in their own directory:

```bash
cmake -S . -B build-legacy \
  -DGGML_CUDA=ON \
  -DLLAMA_BUILD_EXAMPLES=ON \
  -DLLAMA_CURL=OFF \
  -DLLAMA_BUILD_SERVER=OFF \
  -DBUILD_SHARED_LIBS=OFF
cmake --build build-legacy --target random-trimming command-inference --parallel 1

# Continuous trimming, 15% per trim operation
./build-legacy/bin/random-trimming -m /path/to/model.gguf -ngl 99 -trim_pct 15
```

**Features:** occupied-cell tracking, uniform random position sampling, configurable trimming, cache diagnostics, and conversation continuation. The original recorded example used a Phi-3-mini-4k Q4 model with a 2,048-token KV context.

[Full recorded dialogue](logs/random-trimming-output.txt). Logged occupancy changes are distinct from factual retention and do not establish a throughput or VRAM gain. These historical examples do not provide the native workbench's per-graph strict-CUDA audit contract.

### Command Inference

The original fork also includes a few-shot English-to-Linux-command example:

```bash
./build-legacy/bin/command-inference -m /path/to/model.gguf -ngl 99
```

Its task is to translate requests such as **“show all files in directory”** into commands such as `ls -la`. Review generated commands before executing them. This example and the associated [LinLM dataset](https://huggingface.co/datasets/missvector/linux-commands) are separate from the memory experiments.

The [original README](docs/archive/README_fork_43f1bda.md) is preserved as a historical record. Older performance and retention claims there are not presented as newly verified results of the current workbench.

## Datasets and Models

### Datasets

- **LongMemEval cleaned S** — current long-term interactive-memory benchmark; [paper](https://arxiv.org/abs/2410.10813), [official project](https://github.com/xiaowu0162/LongMemEval), [dataset](https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned).
- **Anthropic HH-RLHF, helpful-base** — human preference pairs used in the separate reward/gate study; [dataset](https://huggingface.co/datasets/Anthropic/hh-rlhf).
- **Hand-built memory diagnostics** — 16 small cases for names, updates, retractions, attribution, counterfactuals, and irrelevant personalization; [`memory_cases.jsonl`](contextlab_cpp/data/memory_cases.jsonl).
- **LinLM** — multilingual Linux command-inference data retained from the original fork; [dataset](https://huggingface.co/datasets/missvector/linux-commands).

### Models

| Model | Quantization | Use |
|---|---|---|
| SmolLM2-135M-Instruct | Q4_K_M | Earlier anchors rotation and native attention/gate study |
| Qwen2.5-0.5B-Instruct | Q4_K_M | Earlier rotation, native matrix, and current LongMemEval extractor/answerer |
| Phi-3-mini-4k-instruct | Q4, historical example | Original fork trimming log; not a model in the current LongMemEval matrix |

The current LongMemEval process holds **one Qwen runtime**. Extraction and answering are sequential. The earlier two-model studies also manage runtimes sequentially rather than keeping multiple backbones resident for the comparison.

**Important pins:**

| Asset | Pinned revision |
|---|---|
| Native llama.cpp dependency | `63412d8737b3efa30748dd79ceb2c93487e19f2b` |
| Qwen GGUF distribution | `9217f5db79a29953eb74d5343926648285ec7e67` |
| Cleaned LongMemEval | `98d7416c24c778c2fee6e6f3006e7a073259d48f` |

Full SHA-256 values, URLs, sizes, and patches are in [`configs/longmem.json`](contextlab_cpp/configs/longmem.json), [`vendor/LOCK.json`](contextlab_cpp/vendor/LOCK.json), and [`patches/UPSTREAM_LOCK.json`](contextlab_cpp/patches/UPSTREAM_LOCK.json). Models, full corpora, CUDA Toolkit, build artifacts, and active checkpoints are not committed.

## Checkpoints and Result Export

**Exit codes:** `0` — requested stage complete; `2` — safe pause; `1` — failure to inspect.

The runners save durable outputs, maintain single-writer locks, verify fingerprints on resume, and keep experiment namespaces separate. Changed config/source/build/GPU identity must not be hidden by editing a manifest or reusing an incompatible checkpoint.

Typical LongMemEval reporting and export commands:

```bash
./run.sh longmem-report --out results/cuda-longmem
./run.sh longmem-bundle --out results/cuda-longmem
```

The one-file export is:

```text
contextlab_cpp/results/cuda-longmem/RESULTS_FOR_ASSISTANT.md
```

It contains a readable summary plus a checksum-protected compressed payload for offline import. It is generated after releasing the model runtime on completion, safe pause, or a handled error. Abrupt termination, power loss, or a full disk can prevent finalization; durable prior outputs remain the recovery point.

Published files under `observed_results/` are a separate read-only evidence collection, **not a resumable runtime output directory**. The received paused CSV export is not the full native bundle.

## Reproducibility and Validation

**Strict CUDA:** model execution, attention hooks, native learner operations, and optimizer updates use the CUDA path. The scheduler checks compute-node placement and rejects CPU tensor fallback. CPU tokenization, strings, metadata, I/O, reporting, and explicitly selected reference/unit diagnostics remain allowed.

**Resource guards:** main profiles use GPU cooldown thresholds of **82→72°C**, CPU **95→85°C** when available, device-wide GPU-used memory ceiling **7,168 MiB**, and minimum free GPU memory **512 MiB**. Monitoring is required. Checks occur between operations; they are not a hard real-time thermal guarantee or an exact process-only VRAM measurement.

**Validation layers are kept distinct:**
- Unit/reference checks establish implementation behavior, not semantic model quality.
- Recorded historical LongMemEval code acceptance includes **3/3 CTest suites** and **15/15 native UI HTTP checks**; it is not a new independent GPU benchmark.
- The packaged C++ checker verifies all 276 received EM/F1 values, four-condition pairing, coverage/prompt counts, aggregates, four full archival echoes, and 14 complete answer reviews against the included curated golds/witnesses.
- The full pinned public S was downloaded and SHA-verified during the original deep review. The small packaged checker does not repeat that download or replace missing external-run packing traces.
- Reported bootstrap/sign-flip intervals and p-values are retained as supplied; the small checker recomputes point estimates, not those simulations.

No neural inference, training, API judging, or experiment continuation was performed to prepare the repository update. Native scientific sources/configs remain unchanged from the frozen source release. The delivery was checked against the original `master` baseline `43f1bda72c60349a3458fa0af1bac05762cec7b3` without changing its historical source tree.

## Building Notes

- **Missing `nvcc`:** install a CUDA Toolkit, not just the driver; check `PATH` and host-compiler compatibility. See [`CUDA.md`](contextlab_cpp/docs/CUDA.md).
- **Moved checkout:** use a fresh `CTX_CACHE_DIR` or remove only the affected generated build directory. Do not delete model/data caches or scientific outputs to fix a CMake path mismatch.
- **Shared downloaded assets:** set `CTX_CACHE_DIR`, `CTX_MODEL_DIR`, and `CTX_DATA_DIR` explicitly when reusing caches. Pins and integrity checks still apply.
- **Limited resources:** the default build parallelism is one job. Eight hours and guard thresholds are operational limits, not a guarantee that every profile fits every machine.
- **CPU reference tests:** `CTX_CPU_REFERENCE=1 ./run.sh longmem-test` is an explicitly labeled diagnostic route. Production configurations still require CUDA; `CTX_CUDA=0` is not a fallback switch.
- **Original vs native build:** root CMake and the `contextlab_cpp/` launcher use different source trees. Keep their build directories separate.

For applying the commit ZIP, see [`REPO_UPDATE_RU.md`](docs/REPO_UPDATE_RU.md). The ZIP is an overlay for the existing fork, not another complete upstream source archive.

## Roadmap

- Test adaptive allocation between recent context and retrieved memory.
- Evaluate **question → evidence → answer** consistency, beyond source-turn hits.
- Improve extraction semantics and update handling while keeping raw failures inspectable.
- Extend evaluation beyond the currently completed question type and partial subset.
- Audit full packing traces and evaluate final answers with an appropriate semantic protocol.
- Measure end-to-end time and memory under controlled cache and execution conditions.

These are follow-up experiments, not completed capabilities or measured gains.

## Contributing

PRs welcome. Useful contributions include reproducible CUDA traces, small failing cases, extraction/retrieval diagnostics, and clearly scoped tests.

Please include the recipe/config, model and dataset pins, build/GPU identity, and exact reproduction command. Keep historical CPU, native CUDA, anchors rotation, and LongMemEval outputs separate. Do not commit model weights, full downloaded corpora, private conversations, caches, or active checkpoint directories.

## Citation

```bibtex
@misc{llamadynamiccontext2025,
  author = {V. Firsanova},
  title = {Llama Dynamic Context},
  year = {2025},
  publisher = {GitHub},
  howpublished = {\url{https://github.com/vifirsanova/llama-dynamic-context/}}
}
```

If using the benchmark, models, or underlying runtime in research, also cite their respective papers and projects.

## License

The original fork is distributed under the [MIT License](LICENSE). Native and third-party license notices are retained in [`contextlab_cpp/LICENSE`](contextlab_cpp/LICENSE), [`third_party/`](contextlab_cpp/third_party/), and [`vendor/`](contextlab_cpp/vendor/).

Code licenses do not override model or dataset terms. Dataset excerpts and generated outputs retain their recorded provenance; see the [data notices](observed_results/DATA_NOTICES_RU.md).

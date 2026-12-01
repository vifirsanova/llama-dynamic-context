# LongMemEval — размер работы, без нейронного инференса

500 QA, 495 evidence-session groups; 2000 answer rows.

- Source turns: 246750; oracle turns: 10960.
- Unique extractor generations after exact role/text/chunk deduplication: **226707**.
- Unique extractor prompt tokens: **103318095**.
- Output upper bound: 58036992 tokens (not an expectation).
- Oracle-short fits shared ceiling: 484 / 500; held-out test fit: 436.

No GPU/CPU model forward or training; CPU tokenization only. Native 32768-token Qwen cannot consume typical full S histories; baseline truncation is explicit. Run a CUDA pilot, then decide how many eight-hour resumed windows to allocate. `workload.json` holds per-question counts and token distributions.

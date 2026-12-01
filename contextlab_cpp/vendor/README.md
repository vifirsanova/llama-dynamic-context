# Pinned upstream runtime — CUDA candidate v0.2

Полный архив `contextlab_cuda_candidate.zip` включает **неизменённый** `llama.cpp-63412d8.tar.gz` и upstream MIT license. Pin/URL/SHA-256 находятся в `LOCK.json`; bootstrap не использует moving master.

Распакованное дерево размещается в отдельном launcher cache `deps/llama.cpp-<commit>-ctxcuda-v2`, не поверх v0.1. CMake применяет `patches/ApplyLlamaPatch.cmake`: pre-softmax graph hook, strict scheduler audit и маркированный custom-op CUDA dispatch. Before/after hashes scheduler/CUDA runtime записаны в `patches/UPSTREAM_LOCK.json`; собственные integration sources остаются обозримыми в `patches/`.

В рабочей папке без tar.gz `run.sh` скачает тот же pinned archive и проверит полный SHA-256. В ZIP upstream включён через исходный проверенный archive, без build binaries/toolkit. GGUF/HH не вложены: используются отдельные pinned caches и SHA-256 из configs. Старый archive `contextlab_cpp.zip` относится к v0.1 и **не является strict-CUDA исправлением**.

Компиляция upstream CUDA backend не доказывает успешное исполнение на GPU: актуальные границы — `docs/VALIDATION.md`.

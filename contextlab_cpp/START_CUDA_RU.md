# Запуск на RTX 4070 / 8 GB

**Это новый strict-CUDA candidate v0.2. Старый `contextlab_cpp.zip` — не CUDA-исправление.** Полная CUDA-сборка здесь прошла, но в среде разработки нет NVIDIA GPU: работу kernels, peak VRAM и ночь на вашей карте ещё надо проверить.

## 1. Не смешивать с CPU-серией

Если старый CPU-run ещё идёт — остановите его `Ctrl+C` и дождитесь сохранения/выхода. Старые результаты не удалять и не переносить в новый output. Распакуйте новый ZIP в **отдельную** родительскую папку, не поверх Transformers v1.1 или старого дерева C++.

Кэши **моделей и HH** можно оставить: `~/.cache/contextlab/models` и `~/.cache/contextlab/data`. Перекачивать уже проверенные GGUF не нужно. Новые результаты — `results/cuda-*`; CUDA build использует новый cache `build-cuda-strict-v2`.

## 2. Нужен Toolkit, а не только драйвер

```bash
cd contextlab_cpp
chmod +x run.sh
command -v nvcc
ls /opt/cuda/bin/nvcc /usr/local/cuda/bin/nvcc 2>/dev/null
nvcc --version
nvidia-smi
```

Launcher сам проверяет стандартные пути, если `nvcc` отсутствует в PATH. Не переустанавливайте работающий NVIDIA driver ради compiler. Если Toolkit действительно отсутствует, смотрите [docs/CUDA.md](docs/CUDA.md): для **Arch/pacman** есть явная команда `./run.sh setup-cuda`; для другой ОС — установка toolkit-only пакета своей системы. Дистрибутив вашей машины здесь не предполагался.

## 3. Сначала приёмка, потом ночь

```bash
export CTX_CUDA_ARCHITECTURES=89
export CTX_BUILD_JOBS=1
# Если видны несколько NVIDIA GPU, выберите ОДНУ:
# export CUDA_VISIBLE_DEVICES=0

./run.sh build
./run.sh test         # reference units; НЕ GPU acceptance
./run.sh cuda-check   # настоящие CUDA math/backward/Adam/replay
./run.sh preflight    # обе маленькие GGUF, actual attention/KV/anchors
./run.sh smoke        # 21 режим, 10 gates, короткая training/eval matrix
```

При первой ошибке остановиться и сохранить log. Не включать CPU fallback и не отключать GPU monitor. `Including CPU backend` при сборке — не исполнение графа на CPU: scheduler отклоняет его арифметику до compute. В strict режиме отсутствие GPU/нужной CUDA-операции заканчивается отказом.

После успешной GPU-приёмки:

```bash
./run.sh night
# После Ctrl+C/ресурсной паузы:
./run.sh night --resume
# Веб-интерфейс:
./run.sh ui --port 8080
```

Exit **2** — безопасная пауза с предыдущими durable checkpoints; exit **1** — ошибка. Не редактировать fingerprints для продолжения. Изменения config/source/build/GPU identity требуют нового output.

## 4. Ограничения

- Все 21 режима, frozen LLM, attention/QK/MLP forward/backward, BT/calibration и Adam идут через CUDA. Tokenizer, source-правила якорей, скалярное управление, I/O и отчёты остаются на host.
- Night: две модели **последовательно**, context 768 / batch 32; 8 часов — budget native invocation, не гарантия полного завершения.
- GPU guard: 82→72°C, used VRAM ≤7168 MiB, free ≥512 MiB; NVML обязателен, карта выбирается по UUID. Проверки между операциями, не аппаратный safety interlock. Compiler работает до runtime guard.
- Здесь не измерен actual пик VRAM и не проверена длительная нагрузка при вашем power cap 55 W.
- Native frozen-BT + Bernoulli score-function **не является** точной LoRA/ST копией Transformers v1.1 или воспроизведением внешних статей. Проверки не доказывают рост human usefulness.
- Исходный v1.1 и презентация сохранены без изменений.

При ошибке нужны stdout/stderr с exit code, `nvcc --version`, `nvidia-smi`, `cat /etc/os-release` и появившиеся `results/cuda-check.json`, `results/cuda-preflight/acceptance.json`, `integration.json`, `cuda-preflight.json` либо `results/cuda-smoke/manifest.json` / `events.jsonl`.

Полный отчёт о реально выполненных проверках: [docs/VALIDATION.md](docs/VALIDATION.md).

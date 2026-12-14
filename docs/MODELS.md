# Models

Every model runs locally on CPU. Weights are downloaded once into `./models` (git-ignored) by `scripts/download_models.py` at the exact revisions pinned in [`models.json`](../models.json), and are never committed to this repository.

| Key | Role | Source (pinned revision) | Download | Licence | Notes |
|---|---|---|---|---|---|
| `whisper-medium` | Speech recognition with automatic language detection (99 languages); Whisper `translate` baseline; intelligibility checks | `Systran/faster-whisper-medium` @ `08e178d` | 1,530.6 MB | MIT | CTranslate2 format, run as INT8 on CPU |
| `qwen2.5-7b-instruct` | **Default translator:** any language → English, whole dialogue in one request (context-aware), JSON-schema constrained output | `Qwen/Qwen2.5-7B-Instruct-GGUF` @ `bb5d59e` (Q4_K_M, 2 parts) | 4,683.1 MB | Apache-2.0 | Run with `llama-cpp-python` (CPU wheel), temperature 0 |
| `opus-mt-ja-en` | Japanese → English text translation (Japanese-only baseline) | `Helsinki-NLP/opus-mt-ja-en` @ `0770961` | 306.4 MB | Apache-2.0 | MarianMT, PyTorch weights only |
| `xtts-v2` | Zero-shot cross-lingual voice cloning | `coqui/XTTS-v2` @ `6c2b0d7` | 2,086.6 MB | **Coqui Public Model License 1.0.0: non-commercial only** | User must accept the licence before download (`--accept-xtts-license`). Do not redistribute weights. |
| `ecapa-voxceleb` | Speaker embeddings (similarity score) | `speechbrain/spkrec-ecapa-voxceleb` @ `0f99f2d` | 89.0 MB | Apache-2.0 | Loaded with `pretrained_path` overridden to the local folder so it works offline |
| `htdemucs` | Vocal / accompaniment separation | `adefossez/HTDemucs` @ `cbc8a9b` (via `demucs==4.1.0`) | 84.0 MB (168 MB on disk) | MIT (demucs repository; HF repo has no licence tag) | Stored in the HF cache; files are duplicated on disk because Windows symlinks need Developer Mode |
| `silero-vad` | Voice activity detection | bundled in `silero-vad==6.3` | 0 MB | MIT | No separate download |

## Sharing restrictions

- **XTTS-v2 weights and outputs** are covered by the CPML: non-commercial use only. Generated audio may be shared for non-commercial purposes such as this portfolio, but this project must not be used commercially without a different voice model.
- No weights are redistributed by this repository. Anyone cloning it runs the download script and accepts licences themselves.
- Speaker recordings and speaker embeddings are personal data and are git-ignored.

## Planned comparison model (not yet installed)

| Model | Licence | Why deferred |
|---|---|---|
| Chatterbox (`ResembleAI/chatterbox`) | MIT | Large repository (multiple variants) and likely pins an older PyTorch, so it will get its own environment when the voice-model comparison is run. |

# Local Qwen generation benchmark

This optional, offline command measures a warm CPU model. It needs the existing verified int4 export at `output/models/local-llm` and the optional `onnxruntime-genai` runtime. It checks the export hashes before loading weights and skips the separate position trial. It does not change the serving configuration. A clean CPU application build can run the unit tests without either the model or GenAI.

## Reproduce the run

From the repository root in PowerShell, run these commands in a fresh terminal. The process uses two inference threads.

```powershell
$env:OPENBLAS_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '2'
$env:TOKENIZERS_PARALLELISM = 'false'
.\.venv\Scripts\python.exe -B -m atlas_cloud.generation_benchmark --threads 2
```

A successful run replaces `output/cloud/generation.json` with aggregate metrics, settings and model, fixture and prompt identifiers. Preserve a copy before comparing runs. No prompt or output text is included. A failed check leaves any previous report in place. Use `--rounds 5` for 25 samples of the same five questions. Run `python -m unittest discover -s tests/cloud -p "test_generation_benchmark.py" -q` to verify timing and aggregation with a fake generator.

## Observed on 22 December 2026

The original Qwen3-0.6B int4 export ran with ONNX Runtime GenAI 0.20.0 on a shared Windows host. The weights file `model.onnx.data` had SHA-256 `41975f96e4524e613400fd5b3971846ca2322174a1a1562ad33adf47229c54f6`. Five prompts contained 1,068 input token IDs and generated 185 IDs. None reached the 64-token limit.

| Warm model measurement | p50 | p95 |
| --- | ---: | ---: |
| First generated token | 2,620.22 ms | 2,696.33 ms |
| Complete generation | 4,326.36 ms | 5,326.92 ms |
| Decode after first token | 19.74 tokens/s | 23.36 tokens/s |

The [benchmark](../atlas_cloud/generation_benchmark.py) gives each question its known supporting document from the [fictional fixture](../evals/cloud-pilot.json). It warms up on question six and then runs questions one through five sequentially, using the serving prompt, greedy decoding and a fresh generator for each question.

- The timer starts before generator creation and includes prompt processing. It records the first token immediately after the first `generate_next_token()` and stops when the runtime signals completion.
- Decode speed divides generated IDs after the first by elapsed seconds after the first. Counts include any stop ID returned in the sequence. Answers of one ID have no measurable decode speed.
- p50 is the sample median. Nearest-rank p95 is the maximum at five samples. Shared CPU load affects these values, and a higher speed percentile reflects faster decoding.

Model loading, text tokenisation, retrieval, verification and HTTP delivery are outside the timer. The values do not measure answer quality, time until a browser displays text or production service capacity. Run `python -m atlas_cloud.benchmark` separately for the local extractive application path.

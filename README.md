# ZeroFlops SDK and benchmarks

One frozen open-weight model, thousands of private specialists. [ZeroFlops](https://zeroflops.com) serves each
specialist from a kilobyte-scale `.kmap` adapter (6,976 B on Qwen3-8B, 70× to 300× smaller than a rank-8 LoRA) with
no extra matrix multiplications and the base weights frozen and SHA-256 verified, behind an OpenAI-compatible API.

This repository is everything you need to **use ZeroFlops and check our numbers yourself**:

| Path | What it is |
|---|---|
| `zeroflops/` | Thin Python client for `api.zeroflops.com`: compile, status, versions, artifact download with SHA-256 checks, webhook signature check, and an OpenAI SDK helper. |
| `benchmarks/verify_live.py` | Verifies quality, speed and tenant isolation **directly against the live API** with your own key, on the $2 free credit. |
| `benchmarks/suites.py`, `scoring.py` | The four synthetic SaaS suites behind every quality number, with held-out entities, and their exact metrics. |
| `benchmarks/strong_prompts.py` | The hand-written strong-prompt baselines (full schema, every rule, three worked examples). |
| `benchmarks/bench_decode.py` | The vLLM native and multi-LoRA throughput harness, to run on your own GPU. |
| `results/` | Our raw measured JSON: throughput (Qwen3-8B on RTX 4090, Qwen3-32B on H100), the 10,000-tenant soak, and the real-prose comparison with every sample. |

![Decode throughput on vLLM 0.16, RTX 4090, batch 64, every request a distinct tenant: native vLLM 6,208 tok/s, ZeroFlops .kmap 6,051 tok/s (97.5%), vLLM multi-LoRA r8 2,192 tok/s (35.3%)](assets/card_throughput.png)

## Verify it yourself in 5 minutes

```bash
git clone https://github.com/Webwurks-studio/zeroflops-benchmarks && cd zeroflops-benchmarks
pip install -e .
export ZEROFLOPS_API_KEY=pk_live_...        # free at https://zeroflops.com/console, $2 credit, no card
python benchmarks/verify_live.py            # about $0.10 of credit
```

It runs, against `api.zeroflops.com`:

- **Quality.** The catalog specialists (`std_erp_json`, `std_client_sql`, `std_ticket_route`) on 50 held-out items
  of the public suites, scored with the same metrics as our tables, next to the base model with the same prompt.
  Add `--strong-prompt` to score the base model with the strong prompts too.
- **Speed.** Streamed time to first token and decode rate with each specialist vs the base, and a burst where every
  concurrent request names a different specialist.
- **Isolation.** A long random prefix is warmed on one specialist and timed on another: it must look as cold as a
  never-seen prefix. Add `--key-b` with a key from a second account to run the same test across tenants.
- **Integrity and delete** (`--compile`, one $0.25 compile). Compiles a specialist from 100 public examples, checks
  the artifact's SHA-256, size and base binding against the served base hash at `/healthz`, deletes it, and confirms
  `serving_revoked`, `kv_cache_purged`, `artifact_deleted` and 404s afterwards.

Over the public internet the timings include your network and a shared cluster. The GPU-level comparison with
vLLM multi-LoRA is `benchmarks/bench_decode.py` on your own GPU, next to our raw results.

## Published results (measured)

### Quality on held-out data

Each suite has 100 test examples whose entities never appear in training. PPL drift is WikiText-2 test perplexity
relative to the unadapted base.

| Base | Suite | Base model | With `.kmap` | WikiText-2 PPL drift |
|---|---|---:|---:|---:|
| Qwen3-8B | ERP invoice to JSON (field F1) | 0.00 | 0.999 | -1.19% |
| Qwen3-8B | Client SQL (execution accuracy) | 0.00 | 0.94 | -1.75% |
| Qwen3-8B | Brand voice (style score) | 0.27 | 0.934 | +1.16% |
| Qwen3-8B | Ticket routing (macro F1) | 0.00 | 0.973 | +0.22% |
| Llama-3.1-8B-Instruct | ERP invoice to JSON (field F1) | 0.004 | 1.000 | +1.90% |
| Llama-3.1-8B-Instruct | Brand voice (style score) | 0.25 | 0.968 | +3.93% |
| Qwen3-32B | ERP invoice to JSON (field F1) | 0.00 | 0.995 | -4.50% |
| Qwen3-32B | Brand voice (style score) | 0.38 | 0.85 | -1.85% |

On the live API, the catalog specialists score 0.998 (ERP JSON), 0.94 (SQL) and 0.955 (ticket routing) on 50
held-out items each, against 0.00 for the base model: that is what `verify_live.py` re-measures.

Against a strong prompt (full schema and rules plus three examples, `benchmarks/strong_prompts.py`): ERP JSON ties
(0.998 both), custom SQL exact match 94% vs 34%, brand voice 93.4% vs 95.0% (the prompt wins), ticket routing 97.3%
vs 97.0%. The `.kmap` advantage there is throughput and memory: no per-tenant prompt in the KV cache.

### Real prose

![Held-out G. K. Chesterton essay written from a neutral brief by the prompted base, a 2 MB LoRA and a 7 KB .kmap](assets/card_prose.png)

Style transfer to G. K. Chesterton's *Tremendous Trifles* (1909, public domain): essays 1-20 for training, essays
21-30 held out. All 30 samples per system and the metrics are in
[`results/real_prose_samples.md`](results/real_prose_samples.md) and `results/real_prose_metrics.json`.

| System | Size | Held-out NLL | PPL drift | Loops, sampled (of 30) |
|---|---:|---:|---:|---:|
| Prompted base | 0 B | 3.453 | 0.00% | 0 |
| LoRA r8 | 2,097,152 B | 3.585 | +2.44% | 0 |
| `.kmap` | 6,976 B | **2.936** | **-2.47%** | 0 |

### Throughput and multi-tenant serving

End-to-end decode on vLLM 0.16 (Qwen3-8B-AWQ, one RTX 4090), every request on a different tenant:

| Batch | Native vLLM | ZeroFlops engine, `.kmap` per request | vLLM multi-LoRA r8 |
|---:|---:|---:|---:|
| 1 | 155 tok/s | 155 (99.8%) | 113 (72.9%) |
| 64 | 6,208 tok/s | 6,051 (97.5%) | 2,192 (35.3%) |

The same comparison on Qwen3-32B-AWQ (vLLM 0.16, one H100 80 GB):

| Batch | Native vLLM | ZeroFlops engine, `.kmap` per request | vLLM multi-LoRA r8 |
|---:|---:|---:|---:|
| 1 | 98 tok/s | 97 (99.5%) | 57 (58.1%) |
| 8 | 768 tok/s | 757 (98.6%) | 324 (42.3%) |
| 32 | 2,431 tok/s | 2,396 (98.6%) | 635 (26.1%) |
| 64 | 3,279 tok/s | 3,235 (98.7%) | 704 (21.5%) |

30-minute soak at 10 req/s over 10,000 tenants with 10 adapter adds/deletes per second: all 10,000 adapters stay
resident in 66 MiB of GPU memory, and p99 time-to-first-token is 140.8 ms vs 135.6 ms for native vLLM on the same
trace (+3.8%), with 0 errors ([`results/soak_10k.json`](results/soak_10k.json)).

The native and multi-LoRA columns can be re-run with `benchmarks/bench_decode.py`. **The ZeroFlops column and the
soak ran on our commercial serving engine, which is not part of this repository.** Its raw output is published
alongside ours, and `verify_live.py` checks the live service.

## Where `.kmap` fits, and where it does not

Good fit:

* **Many tenants on one GPU.** Thousands of customer-specific specialists on one frozen quantized base, at
  near-native decode speed, where per-tenant LoRA weights would dominate memory and bandwidth.
* **Format, style and routing tasks.** Structured extraction (JSON, SQL), classification and house voice, on top of
  a base that already knows the domain.
* **Auditable artifacts.** A fixed-size file with a CRC32 and a SHA-256 binding to the exact base weights; the
  runtimes refuse an adapter built for a different checkpoint.

Limitations, measured:

* **It does not teach new knowledge.** A specialist steers what the base already computes. Facts the base lacks stay
  missing: use retrieval.
* **Greedy decoding loops on long-form prose.** With temperature 0, 9 of 10 `.kmap` prose samples fell into a loop
  (LoRA: 6 of 10). Use sampling (temperature 0.7, repetition penalty 1.1 gave 0 of 30). Structured-output tasks are
  unaffected.
* **Drift is small but not zero.** General perplexity moved between -4.5% and +3.9% across the published adapters.
* **Style on 32B trails LoRA.** The Qwen3-32B brand-voice adapter scores 0.85 against 1.00 for LoRA r8. Structured
  output (ERP F1 0.995) is unaffected.
* **Few labels.** With 30-40 labelled examples, a tuned rank-8 LoRA beat our research compilers and a strong prompt
  won 2 of 3 tasks. Compile from 100 to 500 examples.
* **One base per file.** An adapter is bound to one exact checkpoint and quantization. A new base needs a new compile.

## Compile your own

```bash
pip install -e ".[openai]"
export ZEROFLOPS_API_KEY=pk_live_...
python examples/quickstart.py train.jsonl     # compile, wait, chat, download + verify the .kmap
```

Docs: [zeroflops.com/docs](https://zeroflops.com/docs). API reference:
[zeroflops.com/docs/api-reference](https://zeroflops.com/docs/api-reference). MCP server for coding agents:
[zeroflops.com/docs/mcp](https://zeroflops.com/docs/mcp).

## Credit

Adapting a quantized model without changing any of its weights was first shown on CPU by
[@superalesha](https://github.com/alesha-pro/weird-silicon/tree/main/02-pte-tuning) in `02-pte-tuning` (MIT). Thank
you. ZeroFlops' quantized GPU serving engine, compiler, `.kmap` format and kmap-edge runtime are separate,
proprietary commercial software, available at [zeroflops.com](https://zeroflops.com).

## License

The code in this repository (client, suites, scoring, harnesses, verifier) is MIT. See [`LICENSE`](LICENSE).

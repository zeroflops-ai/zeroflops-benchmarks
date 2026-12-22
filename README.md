# ZeroFlops SDK and benchmarks

[ZeroFlops](https://zeroflops.com) gives every one of your customers their own private model, without a GPU bill for
each one. All of them share one base model that never changes. What differs per customer is an adapter, a small file
trained from that customer's examples and named in the request. The API is OpenAI-compatible.

![Tokens per second on one RTX 4090 when every request uses a different customer's model. With 64 at once, the plain model runs at 6,208, ZeroFlops at 6,051 and LoRA at 2,192.](assets/speed.png)

Use this repository to call ZeroFlops from Python and to check our numbers yourself:

| Path | What it is |
|---|---|
| `zeroflops/` | A thin Python client for `api.zeroflops.com`: train, status, versions, downloads with SHA-256 checks, webhook signatures, and an OpenAI SDK helper. |
| `benchmarks/verify_live.py` | Checks quality, speed and isolation **against the live API** with your own key, on the $2 of free credit. |
| `benchmarks/suites.py`, `scoring.py` | The four test sets behind every quality number, about invented companies, and how they are scored. |
| `benchmarks/strong_prompts.py` | The strong prompts we compare with: the full schema, every rule and three worked examples. |
| `benchmarks/bench_decode.py` | The speed test for plain vLLM and vLLM multi-LoRA, to run on your own GPU. |
| `results/` | Our raw results: speed on Qwen3-8B and Qwen3-32B, the 10,000-customer test, and the writing-style test with every sample. |

## Check our numbers yourself

```bash
git clone https://github.com/zeroflops-ai/zeroflops-benchmarks && cd zeroflops-benchmarks
pip install -e .
export ZEROFLOPS_API_KEY=pk_live_...        # free at https://zeroflops.com/console, $2 credit, no card
python benchmarks/verify_live.py            # about six minutes and $0.10 of credit
```

It runs against `api.zeroflops.com`:

- **Quality.** The ready-made models (`std_erp_json`, `std_client_sql`, `std_ticket_route`) on 50 unseen examples each,
  scored like our tables, next to the base model with the same prompt. Add `--strong-prompt` to score the base model
  with the strong prompts too.
- **Speed.** Time to first token and tokens per second with each model against the base, and a burst in which every
  request at once names a different model.
- **Isolation.** A long random text is sent to one model and timed on another: it must look as new as a text nobody has
  sent. Add `--key-b` with a key from a second account to run the same test between two customers.
- **Training and deletion** (`--compile`, $0.25). Trains a model from 100 public examples, checks the file's SHA-256,
  size and base model, deletes it, and confirms `serving_revoked`, `kv_cache_purged`, `artifact_deleted` and the `404`
  afterwards.

After a quiet period the first request can take one to two minutes. Timings include your own network. To compare with
LoRA on the GPU itself, run `benchmarks/bench_decode.py` on your own card and set it beside our raw results.

## Results

These are our own tests, and the jobs are about invented companies.
[The full set, with charts](https://zeroflops.com/docs/benchmarks), is in the docs.

### Quality on unseen examples

100 test examples per job. No name or number in them appears in training. Drift is how far general writing moved
(perplexity on the WikiText-2 test set, against the base model).

| Base model | Job | Base model alone | With an adapter | Drift |
|---|---|---:|---:|---:|
| Qwen3-8B | Invoices to JSON (field F1) | 0.00 | 0.999 | -1.19% |
| Qwen3-8B | Questions to SQL (right rows returned) | 0.00 | 0.94 | -1.75% |
| Qwen3-8B | Brand voice (style score) | 0.27 | 0.934 | +1.16% |
| Qwen3-8B | Tickets to the right queue (macro F1) | 0.00 | 0.973 | +0.22% |
| Llama-3.1-8B-Instruct | Invoices to JSON (field F1) | 0.004 | 1.000 | +1.90% |
| Llama-3.1-8B-Instruct | Brand voice (style score) | 0.25 | 0.968 | +3.93% |
| Qwen3-32B | Invoices to JSON (field F1) | 0.00 | 0.995 | -4.50% |
| Qwen3-32B | Brand voice (style score) | 0.38 | 0.85 | -1.85% |

The base model alone gets a one-line instruction. A strong prompt does far better, so that is the fair comparison:

- **SQL is where a customer's own model pulls ahead.** 94% of its queries return the right rows, against 85% with the
  strong prompt.
- **Invoices, tickets and brand voice are level.** 0.999 against 0.998, 0.973 against 0.970, and 0.934 against 0.950,
  where the prompt wins. The gain there is speed with many customers, not accuracy.

On the live API the ready-made models score 0.998 (invoices), 0.94 (SQL) and 0.955 (tickets) on 50 unseen examples
each. That is what `verify_live.py` measures again.

### Speed with a different model on every request

Tokens per second on vLLM 0.16, 4-bit base models. The percentage is the share of the plain model's speed.

| Qwen3-8B, one RTX 4090 | Plain model | ZeroFlops | vLLM multi-LoRA, rank 8 |
|---|---:|---:|---:|
| 1 request at a time | 155 | 155 (99.8%) | 113 (72.9%) |
| 64 at once | 6,208 | 6,051 (97.5%) | 2,192 (35.3%) |

| Qwen3-32B, one H100 80 GB | Plain model | ZeroFlops | vLLM multi-LoRA, rank 8 |
|---|---:|---:|---:|
| 1 request at a time | 98 | 97 (99.5%) | 57 (58.1%) |
| 8 at once | 768 | 757 (98.6%) | 324 (42.3%) |
| 32 at once | 2,431 | 2,396 (98.6%) | 635 (26.1%) |
| 64 at once | 3,279 | 3,235 (98.7%) | 704 (21.5%) |

### 10,000 customers for 30 minutes

One RTX 4090 answered 10 requests per second for 10,000 customers' models, while every 0.1 seconds one model was
deleted and a new one went live. There were no errors. 99% of requests got their first token within 140.8 ms, against
135.6 ms for the plain model on the same traffic. All 10,000 models took 66 MiB of GPU memory
([`results/soak_10k.json`](results/soak_10k.json)).

You can run the plain and multi-LoRA columns again with `benchmarks/bench_decode.py`. **The ZeroFlops column and the
30-minute test ran on our commercial engine, which is not part of this repository.** Its raw output is in `results/`,
and `verify_live.py` checks the live service.

### Writing in one author's style

Trained on 20 essays from G. K. Chesterton's *Tremendous Trifles* (1909, public domain), tested on the next ten. The
adapter predicted the unseen essays better than the base model with a prompt (loss 2.936 against 3.453, lower is
closer). All 30 samples per system are in [`results/real_prose_samples.md`](results/real_prose_samples.md).

The LoRA in those files (3.585) learned its training essays too closely and did worse than the prompt. In a later run,
which is not in this repository, a better-tuned LoRA came out slightly ahead of ours (2.898 against 2.955). So do not
read this as a win over LoRA.

## Where it fits, and where it does not

It fits software with many customers who each need different answers: JSON and SQL in their own schema, their own
queues and labels, their own tone, on a base model that already knows the subject.

It does not fit everything. What we measured:

- **One customer and a simple job.** A good prompt does as well.
- **New facts.** An adapter changes how the model answers, not what it knows. Keep facts in search or in the prompt.
- **Few examples.** With 30 to 40 of them, a tuned LoRA did better than ours, and a strong prompt won two of three jobs.
  Plan on 100 to 500.
- **The last points of accuracy.** LoRA is level or slightly ahead on most jobs. On brand voice with Qwen3-32B it scored
  1.00 against our 0.85.
- **Long prose without sampling.** At temperature 0, 9 of 10 samples started to repeat themselves (LoRA: 6 of 10). With
  temperature 0.7 and a repetition penalty of 1.1, none of 30 did. JSON and SQL are not affected.
- **Drift is small but not zero.** Between -4.5% and +3.9% across these adapters.
- **Another base model.** An adapter names its exact base model by SHA-256 and loads on no other. A new base needs new
  training.

## Train your own

```bash
pip install -e ".[openai]"
export ZEROFLOPS_API_KEY=pk_live_...
python examples/quickstart.py train.jsonl     # train, wait, chat, download and check the file
```

[Docs](https://zeroflops.com/docs) · [API reference](https://zeroflops.com/docs/api-reference) ·
[MCP server for coding agents](https://zeroflops.com/docs/mcp)

## Credit

Adapting a quantized model without changing any of its weights was first shown on CPU by
[@superalesha](https://github.com/alesha-pro/weird-silicon/tree/main/02-pte-tuning) in `02-pte-tuning` (MIT). Thank
you. ZeroFlops' quantized GPU serving engine, compiler, `.kmap` format and kmap-edge runtime are separate,
proprietary commercial software, available at [zeroflops.com](https://zeroflops.com).

## License

The code in this repository (client, suites, scoring, harnesses, verifier) is MIT. See [`LICENSE`](LICENSE).

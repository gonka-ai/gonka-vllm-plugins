# gonka-poc

A vLLM plugin that runs **Gonka Proof-of-Compute v2 (decode scheme)**.

This line targets **vLLM 0.36 on the V2 model runner**. It needs the vLLM build
from `gonka-ai/vllm`, branch `release/v0.36-decode-int`: that build carries the
engine seams which call this plugin.

> The PREFILL scheme does not exist in this line. A PREFILL request gets
> HTTP 400. For the PREFILL scheme use gonka-poc 0.2.x (vLLM 0.30, V1 runner).

## How it works

* The API server gets a PoC request and sends one engine request per nonce.
* vLLM's scheduler runs these requests like chat: same admission, same KV blocks.
  Chat is paused while PoC rows are in the engine.
* Each nonce starts from a synthetic prompt of `seq_len` embeddings. Then it runs
  `max_tokens` decode steps. Each step snaps the last hidden state to one of 16
  sphere cells, and the cell seeds the next step. The list of cells is the artifact.
* A validator repeats the same nonces and forces the cells of the prover. A nonce
  is a mismatch when the validator prefers another cell by more than `dist_threshold`.

## Install

```bash
pip install "gonka-poc @ git+https://github.com/gonka-ai/gonka-vllm-plugins@decode/vlm036"
```

Start the server as usual, with these flags:

| Flag | Why |
|------|-----|
| `--scheduling-policy priority` | PoC requests go before chat |
| `--worker-extension-cls gonka_poc.worker.PoCWorkerExtension` | MLNode always adds it; the class is empty |

Optional settings go into `--additional-config '{"gonka_poc": {...}}'`:

| Key | Default | Meaning |
|-----|---------|---------|
| `poc_max_batch_size` | 0 | nonces in flight while the node mines; 0 = `--max-num-seqs` |
| `poc_vector_artifacts` | false | also send the vector of each step |

## HTTP API

The engine registers the routes under `/api/v1/pow`.

| Route | Function |
|-------|----------|
| `POST /init/generate` | Start to mine. New chat requests get HTTP 503, open ones are aborted. |
| `POST /stop` | Stop to mine and wait until the engine is idle. |
| `GET /status` | `IDLE` or `GENERATING`, with the round and its rate. |
| `POST /generate` | Compute or validate a list of nonces. |
| `GET /generate/{request_id}` | Result of a queued `/generate`. |
| `GET /versions` | vLLM and plugin versions. |

Request body of `/generate`:

```json
{
  "block_hash": "...", "block_height": 12345, "public_key": "...",
  "node_id": 0, "node_count": 1,
  "nonces": [0, 1, 2],
  "params": {"model": "...", "seq_len": 256, "k_dim": 12, "decode": true, "max_tokens": 256},
  "batch_size": 0,
  "wait": true,
  "validation": {"artifacts": [{"nonce": 0, "k_points_steps": [3, 11, 0]}]},
  "stat_test": {"dist_threshold": 0.027, "p_mismatch": 0.1, "fraud_threshold": 0.01}
}
```

* `params.decode` and `params.max_tokens` are mandatory.
* `params.model` must be the served model name. Otherwise the answer is HTTP 409.
* `batch_size` 0 sends all nonces to the engine at once.
* `validation` starts the comparison. Each artifact needs its full `k_points_steps`.
* `wait: false` puts the job in a queue and returns a `request_id`.
* `vector_b64` in an artifact is always empty. MLNode requires the key.

`/init/generate` takes the same fields without `nonces`, plus `group_id` and
`n_groups`. The nonces of one node are `node_id + group_id * node_count` with the
step `n_groups * node_count`.

With `url`, the node sends artifacts to `{url}/generated` each
`POC_CALLBACK_INTERVAL_SEC` seconds (default 5) and verdicts to `{url}/validated`.
A batch that fails is halved before the retry, so one nonce can arrive twice.
A chat request that PoC aborts ends with HTTP 503, or with an error event in a stream.

## Limits

* Pipeline parallelism is not supported.
* With `--data-parallel-size` above 1, PoC steps run without CUDA graphs.
* The plugin and the vLLM build must have the same line. Another vLLM minor fails
  at the first PoC request.

## Layout

```
src/gonka_poc/
  mixed/       -- the model-runner side: bridge, in-model transforms, chain state
  poc/         -- routes, queue, callbacks, RNG, sphere codebook, validation
  entrypoint/  -- HTTP 503 gate, gonka-vllm-serve
  worker/      -- empty class for --worker-extension-cls
  _compat/     -- private vLLM API of the supported minor
tests/
  unit/        -- no server
  gonka/       -- against a running server
```

ADR-0014 in `docs/adr/` explains why PoC ships as a plugin plus a small vLLM fork.

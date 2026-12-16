# Models

This page covers adding models, connecting to them, and setting their defaults. Every model is a YAML card in `configs/models/`. The **Models** page reads and writes the same files.

## Backends

| Engine | Where it runs | Needs | Swapped? |
|---|---|---|---|
| `ollama` | Ollama on this machine or your network | Ollama running, model pulled | No |
| `openai` | Any server with `/v1/chat/completions`: LM Studio, llama.cpp, a vLLM or TGI cluster, OpenAI, OpenRouter | Base URL, key in an env var | No |
| `vllm` | The lab's own vLLM container on `127.0.0.1:8000` | NVIDIA GPU, Docker, downloaded weights | Yes, one model at a time |
| `laya`, `jev` | Decision-head models that pick a label or a probability (see [below](#decision-models)) | `decision` extra | `jev` is served by vLLM |

"Swapped" means the lab stops one model and starts another. Ollama and endpoint models can run side by side, so benchmarks never wait on them.

## Add an Ollama model

1. Start Ollama: `ollama serve`.
2. On **Models**, click **Add model → Ollama** and enter a model name from the Ollama library (for example `llama3.2:3b`).
3. Click **Pull** on the new card. The download runs as a background job.
4. Click **Test connection**.

From the shell: `uv run dgxlab download-model <card-id>` pulls an Ollama card's model.

If Ollama runs on another host, set `OLLAMA_HOST` before you start the lab.

## Add an OpenAI-compatible endpoint

1. Export the API key under a name of your choice, then restart the lab:

   ```bash
   export MY_PROVIDER_KEY=...
   ./startup.sh
   ```

2. On **Models**, click **Add model → OpenAI-compatible endpoint** and fill in:
   - **Base URL**, for example `https://api.example.com`
   - **Model name on that server**
   - **API key variable**, the *name* of the variable (`MY_PROVIDER_KEY`), never the key itself
3. If the server is not on this machine, tick the box that allows the lab to send prompts and dataset rows to it. Remote servers must use https unless you also tick **Allow plain http**.
4. Click **Test connection**.

The card it writes looks like this:

```yaml
id: my-cluster-model
name: My cluster model
engine: openai
served_name: my-model
endpoint:
  base_url: https://vllm.my-cluster.example.com
  model: org/model-name
  api_key_env: MY_PROVIDER_KEY
  allow_remote: true
  server: vllm        # vllm | openai | other. Only vllm accepts the thinking on/off switch.
```

Keys are read from the environment at call time. They are never written to cards, runs or logs. All fields are listed in [Configuration](../reference/configuration.md#model-cards).

## Serve a model with vLLM on your GPU

1. On **Models**, add a model with **Add model → Hugging Face → vLLM**, or use an existing vLLM card.
2. Click **Download**. Weights are saved under `~/dgx-lab/models/<local_dir>` at a pinned commit. Set `HF_TOKEN` for gated repos.
3. Click **Serve**. The lab stops whatever is being served, starts the new model, waits until it answers, and runs a short check.

From the shell:

```bash
uv run dgxlab download-model <model-id>
uv run dgxlab serve <model-id>
uv run dgxlab stop-serving
```

Only one vLLM model is served at a time. A single **Quick run** needs the model already served. **Benchmarks** and batches swap models for you.

The vLLM image is digest-pinned per platform in `configs/runtime-candidates/vllm-arm64.yaml` and `vllm-amd64.yaml`. Override it with `VLLM_IMAGE=vllm/vllm-openai@sha256:<digest>`. Serving options such as `max_model_len` go in the card's `serve:` block.

## Model settings

Every chat model has saved defaults under **Models → Settings**: a base (system) prompt, a default prompt template, and generation settings (thinking for reasoning models, temperature, max tokens, top-p, penalties, concurrency). A blank field uses the lab default.

A value set on **Quick run** overrides the default for that run only. Each run records the settings it actually used, so runs with different settings show up as separate entries on the Leaderboard.

**Concurrency** sends several requests at once. vLLM batches them, which raises throughput a lot. Per-request latency then includes queueing, so only compare latency between runs with the same concurrency.

## Decision models

Some models answer with a single label or probability from a decision head rather than by generating text. Laya runs in-process and needs the `decision` extra. JEV is served through vLLM. They are scored with the `decision` runner, can play in the [Arena](arena.md), and accept at most 16 labels per dataset.

## Remove a model

**Delete** on a card can remove the downloaded weights, the card, or both, and shows the paths before it deletes anything. A model held by the runtime lock can't be deleted.

# Troubleshooting

This page lists common problems and how to fix them. Start with `uv run dgxlab doctor`: it checks each backend and says what is missing.

## A model isn't ready

| Model type | Symptom | Fix |
|---|---|---|
| Ollama | "not pulled into Ollama yet" | Start `ollama serve`, then click **Pull** on the card (or `uv run dgxlab download-model <id>`) |
| Ollama | Can't connect | Check `OLLAMA_HOST`. In Docker, Ollama on the host is `http://host.docker.internal:11434`. |
| Endpoint | "set the `<VAR>` environment variable" | Export the variable named in `endpoint.api_key_env`, then restart the lab |
| Endpoint | Remote host refused | Tick the allow-remote box on the card (`allow_remote: true`) and use https, or set `insecure_http: true` for a private network |
| vLLM | A single Quick run fails because the model isn't served | Click **Serve** on **Models** first, or use a Benchmark or Batch, which serve for you |
| vLLM | Weights not installed | Click **Download** on the card. Set `HF_TOKEN` for gated repos. |
| vLLM | Serving times out | Large models load slowly. Raise `DGX_LAB_SERVE_TIMEOUT_S`, and check `docker logs -f dgx-lab-vllm`. |

**Test connection** on an Ollama or endpoint card shows the exact error.

## A dataset isn't listed or has 0 rows

Datasets that are downloaded from Hugging Face start empty. Open the dataset on **Datasets** and click **Build**, or run `./scripts/build-large-datasets`. If a build fails its checks, the Datasets page shows which check failed and why. See [Datasets](guides/datasets.md#quality-checks).

## A run won't start

- **"a run is already in progress"**: only one score runs at a time. Wait, or press **Stop** in the strip at the top of the page.
- **"… is busy with … job …"**: a download, serve swap, benchmark or training run holds that resource. Wait for it to finish, or cancel it on the job.
- **Training won't start.** Training needs the lab's vLLM server stopped. Use **Stop the server and start**, or `--stop-server` on the CLI.

## Two runs aren't comparable

**Side by side** compares runs only when the dataset, split, task, scorer and dataset file hash all match. A rebuilt dataset has a new hash. Re-score both models on the current files. See [Results](guides/results.md#comparing-fairly).

## A score looks wrong

1. Run the dataset with **Perfect answers**. It should score 1.0 and pass. If it doesn't, the problem is in the dataset or scorer, not the model.
2. Open the run's **Cases** tab and read a failing row: the raw output, the parsed answer and the expected answer.
3. Reasoning models: check **Prompt** for the thinking setting and max tokens. A reply that is cut off is scored as wrong.

## The UI doesn't load

- Check the server is running on port 8080, or on `DGX_LAB_API_PORT` if you changed it.
- If `web/dist` is missing, `./startup.sh` builds it. That needs Node.js 20+.
- Logs are in `~/dgx-lab/logs/`.

## Still stuck

Open an issue with the output of `uv run dgxlab doctor` and the error message. Remove any API keys or private URLs first.

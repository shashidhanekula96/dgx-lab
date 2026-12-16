# Arena

This page covers the **Arena**, where models play Snake and are ranked by how well they play. It tests multi-step decisions rather than single answers.

## Play a match

1. Open **Arena**.
2. Pick a model. Ready chat models (a served vLLM model, pulled Ollama models, reachable endpoints) and decision models can play. Models that can't play stay listed with the reason.
3. Press **Play**. Each match draws a new random board. The seed is saved, so the match can be replayed.

Three scripted controls are always available to calibrate the leaderboard: `control-oracle` (a pathfinder), `control-random` and `control-straight`. If a model scores the same as `control-straight`, it isn't really playing.

## The game

- A 10×10 board with a wall border.
- A match ends when the snake hits a wall (`wall`) or itself (`body`), goes 500 moves without eating (`starved`), fills the board (`won`), or you press **Stop** (`stopped`).
- A level is two pellets.
- Each turn, the model gets the board as coordinates, its heading, its body, the food, and the moves that are safe right now. It answers with one move. An unreadable reply or a failed call counts as a fault, and the snake keeps its heading.

## Leaderboard

Columns: matches, best score, best and mean level, mean survival steps, legal-move rate, unreadable rate, and p50/p95 decision latency. Compare models on score, level, survival and legal moves.

Tokens per second isn't comparable between a decision model, which returns one label per move, and a chat model, which generates text.

Each match is appended to `~/dgx-lab/logs/arena-sessions.jsonl`. The full replay, including every raw model reply, is saved in `~/dgx-lab/logs/arena-matches/<match_id>.json`. The log schema is in [Schemas](../reference/schemas.md#arena-endpoints-as-built).

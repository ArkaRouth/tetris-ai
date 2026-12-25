# Tetris AI — From Genetic Algorithms to Raw-Grid CoordConv CNN

An end-to-end reinforcement learning and computer vision project that plays **Tetris** live in real time using only screen capture (`mss`) and simulated keyboard inputs (`pydirectinput`)—no memory reading, no game hooks, and no hand-crafted heuristics in the final model.

---

## Progression & Benchmarks

| Stage | Architecture | Input Representation | Lookahead | Headless Avg (1k steps) | Live Gameplay |
| :--- | :--- | :--- | :--- | :---: | :---: |
| **Stage 1** | Genetic Algorithm | 4 hand-crafted features (height, lines, holes, bumpiness) | 1-piece | 283.1 | 55 lines |
| **Stage 2** | PyTorch DQN (MLP) | 4 hand-crafted features | 2-piece | 255.6 | 51 lines |
| **Stage 3 (v1)** | CoordConv CNN (Distill → RL) | Raw `20×10` binary grid + row coordinate channel | 1-piece | 368.2 | 58 lines |
| **Stage 3 (Final)** | **CoordConv CNN (Distill → RL)** | **Raw `20×10` grid + row channel** | **Top-4 Beam (2-piece)** | **368.2** | **145–148 lines** |

---

## Architecture & Training Pipeline

Training a CNN from scratch on raw Tetris grids with pure RL is notoriously sample-inefficient due to sparse early rewards. Stage 3 solves this with a two-phase pipeline:

1. **CoordConv Input (`2 × 20 × 10`):** Standard convolutions are translation-invariant, which is a disadvantage in Tetris where height matters critically. Appending a normalized vertical coordinate gradient channel (`0.0` at top to `1.0` at bottom) lets the network distinguish a hole at row 18 from a hole at row 3.
2. **Phase 1 — Teacher-Student Distillation:** The CNN is first trained via supervised learning to imitate the value function of the Stage 1 Genetic Algorithm teacher across thousands of board afterstates.
3. **Phase 2 — RL Fine-Tuning:** Once bootstrapped, the CNN is fine-tuned via reinforcement learning in a headless simulator (`engine.py`), surpassing its teacher (368.2 vs. 283.1 headless average).
4. **Top-4 Pruned Beam Search:** Evaluating all ~900 2-piece combinations on CPU is too slow for real-time play. Instead, the agent scores all ~30 first-ply afterstates in one batch, keeps the **top 4**, and evaluates `NEXT` piece afterstates only for those 4 (~120 boards total, **10–24 ms on CPU**).

---

## Real-Time Controller & Latency Optimization

Live play at high gravity levels (Level 11–15) is bottlenecked by execution latency rather than model intelligence. Profiling the live loop with `time.perf_counter()` revealed where the time was actually spent:

* **Vision (`mss` + BFS piece isolation):** ~25–35 ms
* **Brain (Batched PyTorch CNN + Top-4 lookahead):** ~10–24 ms
* **Hands (`pydirectinput` dual-wall slam):** ~430–740 ms *(90%+ of total latency)*

### Key Optimizations (58 → 148 Lines Live)
* **Explicit Frame-Accurate `tap()`:** Disabled `pydirectinput.PAUSE` (default `0.1s`) and replaced it with a custom `keyDown`/`keyUp` helper (`hold=32ms, gap=25ms`) tuned to 60 FPS input polling.
* **Direct-Offset SRS Movement:** Replaced wall-slamming with deterministic Super Rotation System (SRS) column offsets from `spawn_col`, cutting average execution time from ~600 ms down to ~200–350 ms.
* **CCW Rotation Shortcut:** Used a single counter-clockwise tap (`z`) for 270° rotations (`rot_idx == 3`) instead of three clockwise taps, saving ~180 ms per move.
* **Line-Clear-Aware Cooldown:** Dynamically adjusted post-drop sleep (`0.30s` on line clears vs. `0.05s` on normal drops) to avoid reading the board mid-animation without losing reaction time to gravity.

---

## Project Structure

```text
├── engine.py              # Headless Tetris simulator & afterstate generator
├── cnn_agent.py           # PyTorch CoordConv CNN architecture
├── eval_cnn.py            # Headless evaluation benchmark script
├── play_cnn_game.py       # Live screen-capture, beam search, and SRS controller
└── cnn_tetris_best.pth    # Trained Stage 3 CoordConv weights

---

## Quickstart

```bash
pip install torch numpy mss pydirectinput
python play_cnn_game.py
```

Click into the game window within 3 seconds. Press `ESC` at any time to stop the bot cleanly.

---

## Disclaimer

Built strictly for educational and research purposes in offline single-player mode. Do not use automated agents on online leaderboards or multiplayer modes.
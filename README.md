# CNN Tetris Bot for *Tetris Forever*

A real-time, vision-based PyTorch CNN agent that plays and clears the **150-line Modern Marathon** in *Tetris Forever* (Digital Eclipse) using DirectX screen capture, pipelined 2-ply afterstate search, and frame-accurate chorded inputs.

> **Demo:**

https://github.com/user-attachments/assets/fb0a87cc-0e5f-456f-91de-f078c698f8f1
 
---

## Performance Highlights

* **150-Line Modern Marathon:** Full clear through Level 15 gravity.
* **Vision Latency:** **~2–3 ms** per frame (down from ~45–50 ms with GDI capture).
* **Effective Brain Latency:** **0 ms** on ~98%+ of placements via background pipelining.
* **Input Execution:** Frame-accurate 2-frame holds with simultaneous rotation + lateral movement.

---

## Key Engineering Features & Optimizations

### 1. DirectX Vision (`dxcam`) + Vectorized NumPy Grid Parsing
* Replaced standard `mss` GDI screen capture (~45 ms) with a background `dxcam` DirectX Desktop Duplication thread running at 120 FPS, capturing both the playfield and Next queue in a single combined region (**~2 ms** latency).
* Replaced nested Python cell-scanning loops with a single vectorized NumPy `reshape` + slice over the center 50% of all `20 × 10` cells to cleanly separate active blocks from background effects.

### 2. Pipelined 2-Ply CNN Afterstate Search (`brain: 0ms`)
* Uses a PyTorch CNN value network (`TetrisCNN`) fed with a 2-channel board tensor (occupancy grid + normalized row-height gradient) to evaluate all reachable afterstates.
* Runs 2-ply lookahead (top-$k$ pruning on the current piece, followed by a single batched CNN forward pass for all ~120 second-ply boards).
* **Asynchronous Pipelining:** While the bot is physically executing the current move (`execute_move`), a `ThreadPoolExecutor` worker precalculates the optimal move for the `Next` piece on the predicted board—reducing perceived inference time to **0 ms** whenever the board matches the prediction (`[PIPE]`).

### 3. Chorded Parallel Inputs & Sub-Millisecond Timing
* **Parallel Rotation + Shift:** Sends rotation (`up`/`z`) and horizontal shift (`left`/`right`) keys simultaneously on the same frame instead of sequentially, shaving **68–136 ms** off high-gravity wall placements (`I->0`, `T->0`, `L->8`).
* **SRS CCW `I`-Piece Optimization:** Uses counter-clockwise rotation (`z`) for left-side vertical `I` placements (`target_col <= 4`), spawning it in column 4 instead of column 5 to save an entire shift cycle.
* **Busy-Wait Spinlock (`spin_sleep`):** Replaces Windows' jittery `time.sleep()` (15.6 ms OS timer granularity) with a `time.perf_counter()` spinlock to guarantee consistent 2-frame (`34 ms`) holds/gaps without dropped taps.

### 4. Adaptive Lock & Line-Clear Synchronization
* Instead of fixed blind sleeps after hard drops, the bot polls `dxcam` at 2 ms intervals and wakes up on the exact frame the dropped piece locks and the next piece spawns, caching that frame for the next loop iteration.
* Tolerates 1–2 cell UI text/sparkle overlaps during clears (`diffs <= 2`) while still catching real misdrops (`diffs >= 4`) and scanning down to row 13 (`max_scan_r = 14`) to track fast-falling Level 13–15 pieces without mistaking stationary stack islands for active pieces.

---

## Tech Stack

* **Model & Search:** PyTorch, NumPy
* **Vision:** `dxcam` (DirectX Desktop Duplication)
* **Input & Window Control:** `pydirectinput`, Win32 `ctypes` (`GetForegroundWindow`, `GetAsyncKeyState`)
* **Concurrency:** `concurrent.futures.ThreadPoolExecutor`

---

## Setup & Usage

1. **Install dependencies** (Windows 10/11):
   ```bash
   pip install torch numpy dxcam pydirectinput

```
2. **Calibrate screen coordinates** (default is 1920×1080):
   Update `BOARD_LEFT`, `BOARD_TOP`, `BOARD_WIDTH`, `BOARD_HEIGHT`, and `NEXT_*` in `main.py` to match your game window.
3. **Run the bot:**
   ```bash
   python main.py
   ```
   Click into the *Tetris Forever* window within 3 seconds. The bot pauses automatically if the window loses focus; press **`ESC`** to stop.

---

## Disclaimer

This is an independent, non-commercial AI and computer vision project created for educational and portfolio purposes. *Tetris®* and *Tetris Forever* are trademarks and copyrights of Tetris Holding and Digital Eclipse. No game files, assets, or binaries are included in this repository.

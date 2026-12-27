import ctypes
import random
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pydirectinput
import torch

from cnn_agent import TetrisCNN
from engine import get_all_afterstates


def is_game_focused(title_keyword="Tetris Forever"):
    hwnd = ctypes.windll.user32.GetForegroundWindow()
    length = ctypes.windll.user32.GetWindowTextLengthW(hwnd)
    buf = ctypes.create_unicode_buffer(length + 1)
    ctypes.windll.user32.GetWindowTextW(hwnd, buf, length + 1)
    title = buf.value.lower()
    return title_keyword.lower() in title and "visual studio code" not in title


pydirectinput.PAUSE = 0.0

BOARD_LEFT = 760
BOARD_TOP = 215
BOARD_WIDTH = 400
BOARD_HEIGHT = 800

NEXT_LEFT = 1190
NEXT_TOP = 200
NEXT_WIDTH = 200
NEXT_HEIGHT = 120
PIECE_COLORS = {
    'I': np.array([0, 240, 240]),    # Cyan
    'O': np.array([255, 198, 0]),    # Golden Yellow (Tetris Forever)
    'T': np.array([160, 0, 240]),    # Purple
    'S': np.array([168, 255, 2]),    # Lime Green (Tetris Forever)
    'Z': np.array([240, 0, 0]),      # Red
    'J': np.array([0, 0, 240]),      # Blue
    'L': np.array([240, 160, 0]),    # Orange
}

PIECES = {
    'I': [[(0, 0), (0, 1), (0, 2), (0, 3)], [(0, 0), (1, 0), (2, 0), (3, 0)]],
    'O': [[(0, 0), (0, 1), (1, 0), (1, 1)]],
    'T': [[(0, 1), (1, 0), (1, 1), (1, 2)], [(0, 0), (1, 0), (1, 1), (2, 0)],
          [(0, 0), (0, 1), (0, 2), (1, 1)], [(0, 1), (1, 0), (1, 1), (2, 1)]],
    'S': [[(0, 1), (0, 2), (1, 0), (1, 1)], [(0, 0), (1, 0), (1, 1), (2, 1)]],
    'Z': [[(0, 0), (0, 1), (1, 1), (1, 2)], [(0, 1), (1, 0), (1, 1), (2, 0)]],
    'J': [[(0, 0), (1, 0), (1, 1), (1, 2)], [(0, 0), (0, 1), (1, 0), (2, 0)],
          [(0, 0), (0, 1), (0, 2), (1, 2)], [(0, 1), (1, 1), (2, 0), (2, 1)]],
    'L': [[(0, 2), (1, 0), (1, 1), (1, 2)], [(0, 0), (1, 0), (2, 0), (2, 1)],
          [(0, 0), (0, 1), (0, 2), (1, 0)], [(0, 0), (0, 1), (1, 1), (2, 1)]],
}

# --- 2. EYES ---
SPAWN_ROWS = 0

import dxcam

# Combined capture box: (left, top, right, bottom) covering Board + Next box
CAPTURE_LEFT = min(BOARD_LEFT, NEXT_LEFT)                               # 760
CAPTURE_TOP = min(BOARD_TOP, NEXT_TOP)                                  # 200
CAPTURE_RIGHT = max(BOARD_LEFT + BOARD_WIDTH, NEXT_LEFT + NEXT_WIDTH)   # 1390
CAPTURE_BOTTOM = max(BOARD_TOP + BOARD_HEIGHT, NEXT_TOP + NEXT_HEIGHT)  # 1015
CAPTURE_REGION = (CAPTURE_LEFT, CAPTURE_TOP, CAPTURE_RIGHT, CAPTURE_BOTTOM)

# Offsets inside the captured frame
B_Y = BOARD_TOP - CAPTURE_TOP    # 15
B_X = BOARD_LEFT - CAPTURE_LEFT  # 0
N_Y = NEXT_TOP - CAPTURE_TOP     # 0
N_X = NEXT_LEFT - CAPTURE_LEFT   # 430


def read_board_from_frame(frame):
    # frame is RGB from dxcam
    img = frame[B_Y:B_Y + BOARD_HEIGHT, B_X:B_X + BOARD_WIDTH]
    cells = img.reshape(20, 40, 10, 40, 3)[:, 10:30, :, 10:30, :]
    mx = cells.max(axis=4)
    mn = cells.min(axis=4)
    mask = ((mx > 140) & ((mx - mn) > 50)) | (mn > 200)
    return (mask.mean(axis=(1, 3)) > 0.70).astype(int).tolist()


def read_next_piece_from_frame(frame):
    # frame is already RGB (no BGR swap needed)
    img = frame[N_Y:N_Y + NEXT_HEIGHT, N_X:N_X + NEXT_WIDTH].astype(float)
    saturation = img.max(axis=2) - img.min(axis=2)
    y, x = np.unravel_index(np.argmax(saturation), saturation.shape)

    if saturation[y, x] < 40:
        return None, img[y, x]

    rgb = img[y, x]
    piece = min(PIECE_COLORS, key=lambda p: np.linalg.norm(rgb - PIECE_COLORS[p]))
    return piece, rgb

def find_and_strip_falling_piece(board, expected_board=None):
    visited = set()
    total_rows = len(board)
    max_scan_r = 14 if expected_board is not None else 6

    for start_r in range(max_scan_r):
        for start_c in range(10):
            if board[start_r][start_c] == 1 and (start_r, start_c) not in visited:
                comp = []
                queue = [(start_r, start_c)]
                visited.add((start_r, start_c))

                while queue:
                    r, c = queue.pop(0)
                    comp.append((r, c))
                    for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                        nr, nc = r + dr, c + dc
                        if (
                            0 <= nr < total_rows
                            and 0 <= nc < 10
                            and board[nr][nc] == 1
                            and (nr, nc) not in visited
                        ):
                            visited.add((nr, nc))
                            queue.append((nr, nc))

                if len(comp) == 4 and all(2 <= c <= 7 for r, c in comp):
                    min_r = min(r for r, c in comp)
                    if min_r >= 4 and expected_board is not None:
                        if any(expected_board[r][c] == 1 for r, c in comp):
                            continue  # Stationary stack island, not a falling piece

                    min_c = min(c for r, c in comp)
                    normalized = sorted((r - min_r, c - min_c) for r, c in comp)

                    for name, rotations in PIECES.items():
                        for rot in rotations:
                            if sorted(rot) == normalized:
                                clean_board = [row[:] for row in board]
                                for r, c in comp:
                                    clean_board[r][c] = 0
                                return name, clean_board[SPAWN_ROWS:], min_c

    return None, board[SPAWN_ROWS:], None


# --- 3. CNN BRAIN ---
ROW_GRADIENT = np.linspace(0.0, 1.0, 20, dtype=np.float32)[:, None]
ROW_CHANNEL = np.broadcast_to(ROW_GRADIENT, (20, 10)).copy()


def board_to_np(board):
    grid = np.array(board, dtype=np.float32)
    return np.stack([grid, ROW_CHANNEL], axis=0)


def pick_best_move_cnn_lookahead(model, board, curr_rotations, next_rotations, top_k=4):
    first_states = get_all_afterstates(board, curr_rotations)
    if not first_states:
        return None

    random.shuffle(first_states)

    # 1. Score all first-ply moves
    boards_1 = np.stack([board_to_np(nb) for nb, _, _, _ in first_states])
    r1_arr = np.array([1.0 + (cl ** 2) * 10.0 for _, cl, _, _ in first_states], dtype=np.float32)

    with torch.no_grad():
        v1 = model(torch.from_numpy(boards_1)).squeeze(1).numpy()
    scores_1 = r1_arr + 0.99 * v1

    if next_rotations is None:
        return first_states[int(np.argmax(scores_1))]

    # 2. Keep only the top_k candidate first moves
    top_indices = np.argsort(scores_1)[-top_k:]

    all_boards_2 = []
    all_r2 = []
    parent_map = []

    for idx1 in top_indices:
        b1 = first_states[idx1][0]
        second_states = get_all_afterstates(b1, next_rotations)
        for b2, cl2, _, _ in second_states:
            all_boards_2.append(board_to_np(b2))
            all_r2.append(1.0 + (cl2 ** 2) * 10.0)
            parent_map.append(idx1)

    if not all_boards_2:
        return first_states[int(np.argmax(scores_1))]

    # 3. Single batched CNN pass for all ~120 second-ply boards
    with torch.no_grad():
        v2 = model(torch.from_numpy(np.stack(all_boards_2))).squeeze(1).numpy()
    scores_2 = np.array(all_r2, dtype=np.float32) + 0.99 * v2

    best_second = {}
    for p_idx, s2 in zip(parent_map, scores_2):
        if p_idx not in best_second or s2 > best_second[p_idx]:
            best_second[p_idx] = s2

    best_idx = max(
        best_second.keys(),
        key=lambda idx1: r1_arr[idx1] + 0.99 * best_second[idx1]
    )
    return first_states[best_idx]


def spin_sleep(duration):
    target = time.perf_counter() + duration
    while time.perf_counter() < target:
        pass

KEY_HOLD = 0.034  # ~25 Hz (20ms down + 20ms up) with zero OS sleep jitter
KEY_GAP = 0.034

def tap(key, hold=KEY_HOLD, gap=KEY_GAP):
    pydirectinput.keyDown(key)
    spin_sleep(hold)
    pydirectinput.keyUp(key)
    if gap > 0:
        spin_sleep(gap)

# Exact leftmost-column shift after rotating clockwise from spawn in SRS
SRS_COL_OFFSET = {
    'I': [0, 2],
    'O': [0],
    'T': [0, 1, 0, 0],
    'S': [0, 1],
    'Z': [0, 1],
    'J': [0, 1, 0, 0],
    'L': [0, 1, 0, 0],
}

# --- 4. FASTER HANDS (DIRECT OFFSET) ---

def execute_move(curr_piece, spawn_col, rot_idx, target_col):
    # 1. Build rotation queue
    if curr_piece == 'I' and rot_idx == 1 and target_col <= 4:
        rot_keys = ['z']
        curr_col = spawn_col + 1
    else:
        rot_keys = ['z'] if rot_idx == 3 else ['up'] * rot_idx
        curr_col = spawn_col + SRS_COL_OFFSET[curr_piece][rot_idx]

    # 2. Build shift queue
    diff = target_col - curr_col
    shift_keys = ['left'] * (-diff) if diff < 0 else ['right'] * diff

    # 3. Execute rotation and shift in parallel (same frame)
    total_steps = max(len(rot_keys), len(shift_keys))
    for i in range(total_steps):
        if i < len(rot_keys):
            pydirectinput.keyDown(rot_keys[i])
        if i < len(shift_keys):
            pydirectinput.keyDown(shift_keys[i])

        spin_sleep(KEY_HOLD)

        if i < len(rot_keys):
            pydirectinput.keyUp(rot_keys[i])
        if i < len(shift_keys):
            pydirectinput.keyUp(shift_keys[i])

        spin_sleep(KEY_GAP if i < total_steps - 1 else 0.020)

    # 4. Hard drop
    tap('space', hold=0.038, gap=0.025)


# --- 5. MAIN LOOP (PIPELINED) ---
if __name__ == "__main__":
    torch.set_num_threads(1)
    model = TetrisCNN()
    model.load_state_dict(torch.load("cnn_tetris_v3.pth", map_location="cpu", weights_only=True))
    model.eval()
    print("Loaded cnn_tetris_v3.pth!")

    print("Starting CNN bot in 3 seconds — click on TETR.IO!")
    time.sleep(3)

    camera = dxcam.create(output_color="RGB")
    camera.start(region=CAPTURE_REGION, target_fps=120, video_mode=True)

    try:
        with ThreadPoolExecutor(max_workers=1) as executor:
            future_move = None
            expected_piece = None
            expected_board = None
            cached_frame = None
            idle_since = None

            print("CNN Bot running... Press ESC to stop.")
            while True:
                if ctypes.windll.user32.GetAsyncKeyState(0x1B) & 0x8000:
                    print("ESC pressed — stopping bot.", flush=True)
                    break

                if not is_game_focused("Tetris Forever"):
                    future_move = None
                    expected_piece = None
                    expected_board = None
                    cached_frame = None
                    idle_since = None
                    time.sleep(0.2)
                    continue

                t0 = time.perf_counter()
                if cached_frame is not None:
                    frame, curr_piece, clean_board, spawn_col = cached_frame
                    cached_frame = None
                else:
                    frame = camera.get_latest_frame()
                    board = read_board_from_frame(frame)
                    curr_piece, clean_board, spawn_col = find_and_strip_falling_piece(board, expected_board)

                if curr_piece is not None:
                    idle_since = None
                    next_piece, next_rgb = read_next_piece_from_frame(frame)
                    next_rots = PIECES[next_piece] if next_piece in PIECES else None
                    t1 = time.perf_counter()

                    # Use precalculated move if piece & board match what we predicted
                    if (
                        future_move is not None
                        and curr_piece == expected_piece
                        and clean_board == expected_board
                    ):
                        move = future_move.result()
                        tag = "PIPE"
                    else:
                        if future_move is not None:
                            piece_ok = (curr_piece == expected_piece)
                            diff_count = sum(
                                clean_board[r][c] != expected_board[r][c]
                                for r in range(20) for c in range(10)
                            )
                            print(
                                f"  [DESYNC] piece_ok={piece_ok} (got {curr_piece}, exp {expected_piece}, "
                                f"rgb={np.round(expected_rgb).astype(int).tolist()}) | board_diffs={diff_count}",
                                flush=True
                            )
                        move = pick_best_move_cnn_lookahead(
                            model, clean_board, PIECES[curr_piece], next_rots, top_k=4
                        )
                        tag = "SYNC"

                    future_move = None
                    t2 = time.perf_counter()

                    if move is None:
                        print("Game Over or no valid move found.", flush=True)
                        break

                    predicted_board, cleared, rot_idx, target_col = move

                    # Precalculate the NEXT piece while hands are busy dropping the current one
                    expected_board = predicted_board
                    expected_piece = None
                    expected_rgb = None
                    if next_piece in PIECES:
                        expected_piece = next_piece
                        expected_rgb = next_rgb
                        future_move = executor.submit(
                            pick_best_move_cnn_lookahead,
                            model, predicted_board, PIECES[next_piece], None, 4
                        )

                    execute_move(curr_piece, spawn_col, rot_idx, target_col)

                    # Wait until the dropped piece locks and the next piece spawns
                    if cleared > 0:
                        time.sleep(0.32)
                        deadline = time.perf_counter() + 0.35  # Covers longer Tetrises & level-up flashes
                    else:
                        deadline = time.perf_counter() + 0.14

                    while time.perf_counter() < deadline:
                        f = camera.get_latest_frame()
                        b = read_board_from_frame(f)
                        p, cb, sc = find_and_strip_falling_piece(b, predicted_board)
                        if p is not None:
                            diffs = sum(
                                cb[r][c] != predicted_board[r][c]
                                for r in range(20) for c in range(10)
                            )
                            # 0 = exact match; 1-2 = locked cleanly with UI text/sparkle overlap
                            # (an unlocked or misdropped 4-cell piece always has diffs >= 4)
                            if diffs <= 2:
                                cached_frame = (f, p, cb, sc)
                                break
                        spin_sleep(0.002)

                    t3 = time.perf_counter()
                    print(
                        f"[{tag}] {curr_piece}->{target_col} | "
                        f"vision:{(t1-t0)*1000:.0f}ms | "
                        f"brain:{(t2-t1)*1000:.0f}ms | "
                        f"hands:{(t3-t2)*1000:.0f}ms",
                        flush=True
                    )
                else:
                    if idle_since is None:
                        idle_since = time.perf_counter()
                    elif time.perf_counter() - idle_since > 1.5:
                        top_filled = sum(sum(row) for row in board[:6])
                        total_filled = sum(sum(row) for row in board)
                        print(f"[IDLE] No 4-cell piece in rows 0-5 | top6={top_filled} | total={total_filled}", flush=True)
                        idle_since = time.perf_counter()
                    time.sleep(0.01)
    finally:
        camera.stop()
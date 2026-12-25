import time
import mss
import numpy as np
import pydirectinput
import torch
import random

from cnn_agent import TetrisCNN
from engine import get_all_afterstates
from engine import get_all_afterstates

import ctypes

def is_game_focused(title_keyword="tetris forever"):
    hwnd = ctypes.windll.user32.GetForegroundWindow()
    length = ctypes.windll.user32.GetWindowTextLengthW(hwnd)
    buf = ctypes.create_unicode_buffer(length + 1)
    ctypes.windll.user32.GetWindowTextW(hwnd, buf, length + 1)
    title = buf.value.lower()
    return title_keyword in title and "visual studio code" not in title    

pydirectinput.PAUSE = 0.0

# --- 1. CALIBRATED GAME SETTINGS ---
BOARD_LEFT = 760
BOARD_TOP = 215
BOARD_WIDTH = 400
BOARD_HEIGHT = 800
BG_BRIGHTNESS_THRESHOLD = 65

NEXT_LEFT = 1190
NEXT_TOP = 200
NEXT_WIDTH = 200
NEXT_HEIGHT = 120

PIECE_COLORS = {
    'I': np.array([0, 240, 240]),    # Cyan
    'O': np.array([240, 240, 0]),    # Yellow
    'T': np.array([160, 0, 240]),    # Purple
    'S': np.array([0, 240, 0]),      # Green
    'Z': np.array([240, 0, 0]),      # Red
    'J': np.array([0, 0, 240]),      # Blue
    'L': np.array([240, 160, 0]),    # Orange
}

PIECES = {
    'I': [[(0,0), (0,1), (0,2), (0,3)], [(0,0), (1,0), (2,0), (3,0)]],
    'O': [[(0,0), (0,1), (1,0), (1,1)]],
    'T': [[(0,1), (1,0), (1,1), (1,2)], [(0,0), (1,0), (1,1), (2,0)],
          [(0,0), (0,1), (0,2), (1,1)], [(0,1), (1,0), (1,1), (2,1)]],
    'S': [[(0,1), (0,2), (1,0), (1,1)], [(0,0), (1,0), (1,1), (2,1)]],
    'Z': [[(0,0), (0,1), (1,1), (1,2)], [(0,1), (1,0), (1,1), (2,0)]],
    'J': [[(0,0), (1,0), (1,1), (1,2)], [(0,0), (0,1), (1,0), (2,0)],
          [(0,0), (0,1), (0,2), (1,2)], [(0,1), (1,1), (2,0), (2,1)]],
    'L': [[(0,2), (1,0), (1,1), (1,2)], [(0,0), (1,0), (2,0), (2,1)],
          [(0,0), (0,1), (0,2), (1,0)], [(0,0), (0,1), (1,1), (2,1)]],
}

# --- 2. EYES ---
def read_board(sct):
    monitor = {
        "top": BOARD_TOP,
        "left": BOARD_LEFT,
        "width": BOARD_WIDTH,
        "height": BOARD_HEIGHT,
    }
    img = np.array(sct.grab(monitor))[:, :, :3]  # BGR
    cell_h = BOARD_HEIGHT / 20
    cell_w = BOARD_WIDTH / 10

    board = [[0] * 10 for _ in range(20)]
    for r in range(20):
        for c in range(10):
            cy = int((r + 0.5) * cell_h)
            cx = int((c + 0.5) * cell_w)
            b, g, r_val = img[cy, cx]
            brightness = (int(b) + int(g) + int(r_val)) / 3
            board[r][c] = 1 if brightness > BG_BRIGHTNESS_THRESHOLD else 0
    return board

def read_next_piece(sct):
    monitor = {
        "top": NEXT_TOP,
        "left": NEXT_LEFT,
        "width": NEXT_WIDTH,
        "height": NEXT_HEIGHT,
    }
    img = np.array(sct.grab(monitor))[:, :, :3].astype(float)  # BGR
    # Saturation ignores white highlights/borders and finds the true piece color
    saturation = img.max(axis=2) - img.min(axis=2)
    y, x = np.unravel_index(np.argmax(saturation), saturation.shape)

    if saturation[y, x] < 40:
        return None, img[y, x][::-1]

    b, g, r = img[y, x]
    rgb = np.array([r, g, b], dtype=float)
    piece = min(PIECE_COLORS, key=lambda p: np.linalg.norm(rgb - PIECE_COLORS[p]))
    return piece, rgb

def find_and_strip_falling_piece(board):
    visited = set()

    for start_r in range(4):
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
                        if 0 <= nr < 20 and 0 <= nc < 10 and board[nr][nc] == 1 and (nr, nc) not in visited:
                            visited.add((nr, nc))
                            queue.append((nr, nc))

                if len(comp) == 4 and all(2 <= c <= 7 for r, c in comp):
                    min_r = min(r for r, c in comp)
                    min_c = min(c for r, c in comp)
                    normalized = sorted((r - min_r, c - min_c) for r, c in comp)

                    for name, rotations in PIECES.items():
                        for rot in rotations:
                            if sorted(rot) == normalized:
                                clean_board = [row[:] for row in board]
                                for r, c in comp:
                                    clean_board[r][c] = 0
                                return name, clean_board, min_c

    return None, board, None

# --- 3. DQN BRAIN ---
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

    # Fallback to 1-piece if NEXT wasn't detected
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

def tap(key, hold=0.04, gap=0.03):
    pydirectinput.keyDown(key)
    time.sleep(hold)
    pydirectinput.keyUp(key)
    time.sleep(gap)

# --- 4. FASTER HANDS (DUAL-WALL SLAM) ---
def execute_move(rot_idx, target_col, piece_width):
    # 1. Rotate first
    for _ in range(rot_idx):
        tap('up', hold=0.04, gap=0.04)

    # 2. Slam to the closer wall
    if target_col <= 4:
        for _ in range(5):
            tap('left', hold=0.035, gap=0.03)
        for _ in range(target_col):
            tap('right', hold=0.04, gap=0.03)
    else:
        for _ in range(5):
            tap('right', hold=0.035, gap=0.03)
        rightmost_col = 10 - piece_width
        for _ in range(rightmost_col - target_col):
            tap('left', hold=0.04, gap=0.03)

    # 3. Hard drop
    tap('space', hold=0.04, gap=0.05)

# --- 5. MAIN LOOP ---
if __name__ == "__main__":
    model = TetrisCNN()
    model.load_state_dict(torch.load("cnn_tetris_best.pth", map_location="cpu", weights_only=True))
    model.eval()
    print("Loaded cnn_tetris_best.pth!")

    print("Starting DQN bot in 3 seconds — click on Tetris Forever!")
    time.sleep(3)

    with mss.MSS() as sct:
        print("DQN Bot running... Press Ctrl+C in terminal to stop.")
        while True:
            if ctypes.windll.user32.GetAsyncKeyState(0x1B) & 0x8000:  # ESC key
                print("ESC pressed — stopping bot.", flush=True)
                break

            if not is_game_focused("tetris forever"):
                time.sleep(0.2)
                continue

            board = read_board(sct)
            curr_piece, clean_board, spawn_col = find_and_strip_falling_piece(board)

            if curr_piece is not None:
                next_piece, _ = read_next_piece(sct)
                next_rots = PIECES[next_piece] if next_piece in PIECES else None

                move = pick_best_move_cnn_lookahead(
                    model, clean_board, PIECES[curr_piece], next_rots, top_k=4
                )
                if move is None:
                    print("Game Over or no valid move found.", flush=True)
                    break

                _, cleared, rot_idx, target_col = move
                shape = PIECES[curr_piece][rot_idx]
                piece_width = max(c for r, c in shape) - min(c for r, c in shape) + 1

                print(f"[CNN] {curr_piece} (Next: {next_piece}) -> rot {rot_idx}, col {target_col}", flush=True)
                execute_move(rot_idx, target_col, piece_width)
                time.sleep(0.40 if cleared > 0 else 0.16)
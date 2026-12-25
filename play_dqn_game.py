import time
import mss
import numpy as np
import pydirectinput
import torch
import random

from dqn_agent import TetrisDQN
from engine import get_all_afterstates
from brain import extract_features

import ctypes

def is_game_focused(title_keyword="Tetris"):
    hwnd = ctypes.windll.user32.GetForegroundWindow()
    length = ctypes.windll.user32.GetWindowTextLengthW(hwnd)
    buf = ctypes.create_unicode_buffer(length + 1)
    ctypes.windll.user32.GetWindowTextW(hwnd, buf, length + 1)
    return title_keyword.lower() in buf.value.lower()    

#pydirectinput.PAUSE = 0.02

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
def pick_best_move_dqn(model, board, piece_rotations):
    afterstates = get_all_afterstates(board, piece_rotations)
    if not afterstates:
        return None

    random.shuffle(afterstates)

    features_list = [list(extract_features(nb, cl)) for nb, cl, _, _ in afterstates]
    rewards_list = [1 + (cl ** 2) * 10 for _, cl, _, _ in afterstates]

    with torch.no_grad():
        x = torch.tensor(features_list, dtype=torch.float32)
        future_vals = model(x).squeeze(1)
        scores = torch.tensor(rewards_list, dtype=torch.float32) + 0.99 * future_vals
        best_idx = int(torch.argmax(scores).item ())

    return afterstates[best_idx]  # (new_board, cleared, rot_idx, target_col)

def pick_best_move_dqn_lookahead(model, board, curr_rotations, next_rotations):
    first_states = get_all_afterstates(board, curr_rotations)
    if not first_states:
        return None

    random.shuffle(first_states)

    # Fallback to 1-piece DQN if NEXT piece wasn't detected
    if next_rotations is None:
        return pick_best_move_dqn(model, board, curr_rotations)

    all_features = []
    all_r2 = []
    # Track which first_state index each second_state belongs to
    parent_map = []

    for idx1, (b1, cl1, _, _) in enumerate(first_states):
        second_states = get_all_afterstates(b1, next_rotations)
        if not second_states:
            continue
        for b2, cl2, _, _ in second_states:
            all_features.append(list(extract_features(b2, cl2)))
            all_r2.append(1 + (cl2 ** 2) * 10)
            parent_map.append(idx1)

    if not all_features:
        return pick_best_move_dqn(model, board, curr_rotations)

    # Single batched forward pass for all ~900 2-ply states
    with torch.no_grad():
        x = torch.tensor(all_features, dtype=torch.float32)
        v2 = model(x).squeeze(1)
        r2_t = torch.tensor(all_r2, dtype=torch.float32)
        second_scores = (r2_t + 0.99 * v2).tolist()

    # For each first move, find the best possible second-move score
    best_second_for_parent = {}
    for p_idx, s2 in zip(parent_map, second_scores):
        if p_idx not in best_second_for_parent or s2 > best_second_for_parent[p_idx]:
            best_second_for_parent[p_idx] = s2

    best_idx = None
    best_total = float('-inf')
    for idx1, (_, cl1, _, _) in enumerate(first_states):
        if idx1 not in best_second_for_parent:
            continue
        r1 = 1 + (cl1 ** 2) * 10
        total = r1 + 0.99 * best_second_for_parent[idx1]
        if total > best_total:
            best_total = total
            best_idx = idx1

    return first_states[best_idx] if best_idx is not None else first_states[0]

# --- 4. FASTER HANDS (DUAL-WALL SLAM) ---
def execute_move(rot_idx, target_col, piece_width):
    # 1. Rotate first
    for _ in range(rot_idx):
        pydirectinput.press('up')
        time.sleep(0.05)

    # 2. Slam to the closer wall (immune to SRS rotation offsets)
    if target_col <= 4:
        for _ in range(5):
            pydirectinput.press('left')
            time.sleep(0.03)
        for _ in range(target_col):
            pydirectinput.press('right')
            time.sleep(0.04)
    else:
        for _ in range(5):
            pydirectinput.press('right')
            time.sleep(0.03)
        rightmost_col = 10 - piece_width
        for _ in range(rightmost_col - target_col):
            pydirectinput.press('left')
            time.sleep(0.04)

    # 3. Hard drop
    pydirectinput.press('space')
    time.sleep(0.10)

# --- 5. MAIN LOOP ---
if __name__ == "__main__":
    model = TetrisDQN(input_dim=4)
    model.load_state_dict(torch.load("dqn_tetris_best.pth", weights_only=True))
    model.eval()
    print("Loaded dqn_tetris_best.pth!")

    print("Starting DQN bot in 3 seconds — click on Tetris Forever!")
    time.sleep(3)

    with mss.MSS() as sct:
        print("DQN Bot running... Press Ctrl+C in terminal to stop.")
        while True:
            if not is_game_focused("Tetris"):
                time.sleep(0.2)
                continue

            board = read_board(sct)
            curr_piece, clean_board, spawn_col = find_and_strip_falling_piece(board)

            if curr_piece is not None:
                next_piece, _ = read_next_piece(sct)
                next_rots = PIECES[next_piece] if next_piece in PIECES else None

                move = pick_best_move_dqn_lookahead(
                    model, clean_board, PIECES[curr_piece], next_rots
                )
                if move is None:
                    print("Game Over or no valid move found.")
                    break

                _, _, rot_idx, target_col = move
                shape = PIECES[curr_piece][rot_idx]
                piece_width = max(c for r, c in shape) - min(c for r, c in shape) + 1

                print(f"[DQN] {curr_piece} (Next: {next_piece}) -> rot {rot_idx}, col {target_col}", flush=True)
                execute_move(rot_idx, target_col, piece_width)
                time.sleep(0.22)
            else:
                time.sleep(0.015)
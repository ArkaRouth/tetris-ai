import time
import mss
import numpy as np
import pydirectinput
from brain import pick_best_move, pick_best_move_lookahead

# --- 1. CALIBRATE THESE FOR YOUR INSTALLED GAME ---
BOARD_LEFT = 760
BOARD_TOP = 215
BOARD_WIDTH = 400
BOARD_HEIGHT = 800

NEXT_LEFT = 1190
NEXT_TOP = 200
NEXT_WIDTH = 200
NEXT_HEIGHT = 120

BG_BRIGHTNESS_THRESHOLD = 65  # Pixels darker than this = 0 (empty), brighter = 1 (block)
BEST_WEIGHTS = [-0.33, 0.21, -0.38, -0.13]  # Replace with your best_weights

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

PIECE_COLORS = {
    'I': np.array([0, 240, 240]),    # Cyan
    'O': np.array([240, 240, 0]),    # Yellow
    'T': np.array([160, 0, 240]),    # Purple
    'S': np.array([0, 240, 0]),      # Green
    'Z': np.array([240, 0, 0]),      # Red
    'J': np.array([0, 0, 240]),      # Blue
    'L': np.array([240, 160, 0]),    # Orange
}

# --- 2. EYES ---
def read_board(sct):
    monitor = {
        "top": BOARD_TOP,
        "left": BOARD_LEFT,
        "width": BOARD_WIDTH,
        "height": BOARD_HEIGHT,
    }
    img = np.array(sct.grab(monitor))[:, :, :3]  # BGR format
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
    img = np.array(sct.grab(monitor))[:, :, :3]  # BGR
    brightness = img.mean(axis=2)
    y, x = np.unravel_index(np.argmax(brightness), brightness.shape)
    b, g, r = img[y, x]
    rgb = np.array([r, g, b], dtype=float)

    if brightness[y, x] < BG_BRIGHTNESS_THRESHOLD:
        return None, rgb

    piece = min(PIECE_COLORS, key=lambda p: np.linalg.norm(rgb - PIECE_COLORS[p]))
    return piece, rgb

def find_and_strip_falling_piece(board):
    falling_cells = [(r, c) for r in range(4) for c in range(10) if board[r][c] == 1]
    if len(falling_cells) != 4:
        return None, board

    clean_board = [row[:] for row in board]
    for r, c in falling_cells:
        clean_board[r][c] = 0

    min_r = min(r for r, c in falling_cells)
    min_c = min(c for r, c in falling_cells)
    normalized = sorted((r - min_r, c - min_c) for r, c in falling_cells)

    for name, rotations in PIECES.items():
        for rot in rotations:
            if sorted(rot) == normalized:
                return name, clean_board

    return None, clean_board

# --- 3. HANDS ---
def execute_move(rot_idx, target_col):
    # 1. Rotate first
    for _ in range(rot_idx):
        pydirectinput.press('up')
        time.sleep(0.05)

    # 2. Slam all the way to the left wall (col 0) regardless of spawn/rotation offset
    for _ in range(5):
        pydirectinput.press('left')
        time.sleep(0.03)

    # 3. Move right exactly `target_col` times from the left wall
    for _ in range(target_col):
        pydirectinput.press('right')
        time.sleep(0.04)

    # 4. Hard drop
    pydirectinput.press('space')
    time.sleep(0.10)

# --- 4. MAIN: TEST NEXT PIECE DETECTION FIRST ---
if __name__ == "__main__":
    print("Starting 2-piece lookahead bot in 3 seconds — click on Tetris Forever!")
    time.sleep(3)

    with mss.MSS() as sct:
        print("Bot running... Press Ctrl+C in terminal to stop.")
        while True:
            board = read_board(sct)
            curr_piece, clean_board = find_and_strip_falling_piece(board)
            next_piece, _ = read_next_piece(sct)

            if curr_piece is not None and next_piece is not None:
                move = pick_best_move_lookahead(
                    clean_board, PIECES[curr_piece], PIECES[next_piece], BEST_WEIGHTS
                )
                if move is None:
                    print("Game Over or no valid move found.")
                    break

                _, _, rot_idx, target_col = move
                print(f"Curr: {curr_piece} | Next: {next_piece} -> rot {rot_idx}, col {target_col}")
                execute_move(rot_idx, target_col)
                time.sleep(0.20)  # Give the game a moment to spawn the next piece
            else:
                time.sleep(0.02)
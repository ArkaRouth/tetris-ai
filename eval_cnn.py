import random
import numpy as np
import torch

from cnn_agent import TetrisCNN
from engine import get_all_afterstates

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

ROW_GRADIENT = np.linspace(0.0, 1.0, 20, dtype=np.float32)[:, None]
ROW_CHANNEL = np.broadcast_to(ROW_GRADIENT, (20, 10)).copy()

def board_to_np(board):
    grid = np.array(board, dtype=np.float32)
    return np.stack([grid, ROW_CHANNEL], axis=0)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def eval_cnn(model_path="cnn_tetris_best.pth", games=10):
    model = TetrisCNN().to(device)
    model.load_state_dict(torch.load(model_path, map_location=device, weights_only=True))
    model.eval()

    piece_names = list(PIECES.keys())
    results = []

    for g in range(1, games + 1):
        piece_rng = random.Random(g)  # Exact same piece sequence for V2 and V3
        board = [[0] * 10 for _ in range(20)]
        total_lines = 0

        while True:
            piece = piece_rng.choice(piece_names)
            afterstates = get_all_afterstates(board, PIECES[piece])
            if not afterstates:
                break

            random.shuffle(afterstates)
            boards_np = np.stack([board_to_np(nb) for nb, _, _, _ in afterstates])
            rewards_np = np.array([1.0 + (cl ** 2) * 10.0 for _, cl, _, _ in afterstates], dtype=np.float32)

            with torch.no_grad():
                x = torch.from_numpy(boards_np).to(device)
                future_vals = model(x).squeeze(1).cpu().numpy()
                scores = rewards_np + 0.99 * future_vals
                best_idx = int(np.argmax(scores))

            board, cleared, _, _ = afterstates[best_idx]
            total_lines += cleared

        results.append(total_lines)
        print(f"[CNN] Game {g:2d}/{games} -> {total_lines:5d} lines", flush=True)

    print(f"CNN Average: {sum(results)/len(results):.1f} | Best: {max(results)}\n", flush=True)
    return results

if __name__ == "__main__":
    print("--- Evaluating Phase 1: V2 CNN ---")
    eval_cnn("cnn_tetris_v2.pth")

    print("--- Evaluating Phase 2: V3 CNN ---")
    eval_cnn("cnn_tetris_v3.pth")
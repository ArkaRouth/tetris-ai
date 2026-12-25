import random
import torch
from dqn_agent import TetrisDQN
from engine import get_all_afterstates
from brain import extract_features, pick_best_move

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

BEST_WEIGHTS = [-0.33, 0.21, -0.38, -0.13]  # Stage 1 GA weights

def eval_dqn(model_path="dqn_tetris_best.pth", games=10, max_steps=1000):
    model = TetrisDQN(input_dim=4)
    model.load_state_dict(torch.load(model_path, weights_only=True))
    model.eval()

    piece_names = list(PIECES.keys())
    results = []

    for g in range(1, games + 1):
        board = [[0] * 10 for _ in range(20)]
        total_lines = 0

        for _ in range(max_steps):
            piece = random.choice(piece_names)
            afterstates = get_all_afterstates(board, PIECES[piece])
            if not afterstates:
                break

            features_list = [list(extract_features(nb, cl)) for nb, cl, _, _ in afterstates]
            rewards_list = [1 + (cl ** 2) * 10 for _, cl, _, _ in afterstates]
            with torch.no_grad():
                x = torch.tensor(features_list, dtype=torch.float32)
                future_vals = model(x).squeeze(1)
                scores = torch.tensor(rewards_list, dtype=torch.float32) + 0.99 * future_vals
                best_idx = int(torch.argmax(scores).item())

            board, cleared, _, _ = afterstates[best_idx]
            total_lines += cleared

        results.append(total_lines)
        print(f"[DQN] Game {g:2d}/{games} -> {total_lines:4d} lines")

    print(f"DQN Average: {sum(results)/len(results):.1f} | Best: {max(results)}\n")
    return results

def eval_ga(games=10, max_steps=1000):
    piece_names = list(PIECES.keys())
    results = []

    for g in range(1, games + 1):
        board = [[0] * 10 for _ in range(20)]
        total_lines = 0

        for _ in range(max_steps):
            piece = random.choice(piece_names)
            move = pick_best_move(board, PIECES[piece], BEST_WEIGHTS)
            if move is None:
                break
            board, cleared, _, _ = move
            total_lines += cleared

        results.append(total_lines)
        print(f"[GA ] Game {g:2d}/{games} -> {total_lines:4d} lines")

    print(f"GA  Average: {sum(results)/len(results):.1f} | Best: {max(results)}\n")
    return results

if __name__ == "__main__":
    print("--- Evaluating Stage 2 DQN (dqn_tetris_best.pth) ---")
    eval_dqn("dqn_tetris_best.pth", games=10)
    print("--- Evaluating Stage 1 Genetic Algorithm ---")
    eval_ga(games=10)
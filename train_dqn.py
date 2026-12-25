import random
import torch
from dqn_agent import DQNAgent

from engine import get_all_afterstates
from brain import extract_features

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

def get_all_next_states(board, piece_rotations):
    candidates = []
    cols = len(board[0])
    for new_board, lines_cleared, rot_idx, col in get_all_afterstates(board, piece_rotations):
        features = list(extract_features(new_board, lines_cleared))
        reward = 1 + (lines_cleared ** 2) * cols
        candidates.append((features, reward, new_board, lines_cleared, rot_idx, col))
    return candidates


def train(episodes=1500, max_steps_per_ep=500):
    agent = DQNAgent(lr=1e-3, gamma=0.99, buffer_size=30000, batch_size=512)
    piece_names = list(PIECES.keys())

    best_lines = 0
    recent_lines = []

    print("Starting upgraded DQN training...")
    for ep in range(1, episodes + 1):
        board = [[0] * 10 for _ in range(20)]
        curr_features = [0, 0, 0, 0]
        total_lines = 0

        for step in range(max_steps_per_ep):
            piece_name = random.choice(piece_names)
            candidates = get_all_next_states(board, PIECES[piece_name])

            if not candidates:
                # Strong game-over penalty so the net learns to avoid topping out
                agent.remember(curr_features, -50.0, [0, 0, 0, 0], True)
                break

            next_features_list = [c[0] for c in candidates]

            # Epsilon-greedy using immediate reward + gamma * predicted future value
            if random.random() < agent.epsilon:
                chosen_idx = random.randrange(len(candidates))
            else:
                with torch.no_grad():
                    x = torch.tensor(next_features_list, dtype=torch.float32)
                    future_vals = agent.model(x).squeeze(1)
                    rewards_vec = torch.tensor([c[1] for c in candidates], dtype=torch.float32)
                    total_q = rewards_vec + agent.gamma * future_vals
                    chosen_idx = int(torch.argmax(total_q).item())

            next_features, reward, next_board, lines_cleared, _, _ = candidates[chosen_idx]

            # Store transition: penalize holes/bumpiness implicitly via -50 game over
            agent.remember(curr_features, reward, next_features, False)

            board = next_board
            curr_features = next_features
            total_lines += lines_cleared

            agent.train_step()

        # Decay epsilon and sync target network ONCE per episode
        agent.decay_epsilon()
        if ep % 10 == 0:
            agent.sync_target()

        recent_lines.append(total_lines)
        if len(recent_lines) > 20:
            recent_lines.pop(0)

        if total_lines > best_lines:
            best_lines = total_lines
            torch.save(agent.model.state_dict(), "dqn_tetris_best.pth")

        if ep % 25 == 0 or ep == 1:
            avg_lines = sum(recent_lines) / len(recent_lines)
            print(
                f"Ep {ep:4d}/{episodes} | "
                f"Lines: {total_lines:3d} | "
                f"Avg(20): {avg_lines:5.1f} | "
                f"Best: {best_lines:3d} | "
                f"Epsilon: {agent.epsilon:.3f}"
            )

    torch.save(agent.model.state_dict(), "dqn_tetris_final.pth")
    print(f"Training complete! Best lines cleared: {best_lines}")

if __name__ == "__main__":
    train(episodes=1500)
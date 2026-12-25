import random
from collections import deque
import torch
import torch.nn as nn
import torch.optim as optim

# Rough scaling factors so all 4 features sit around [0, 1]
FEAT_SCALE = torch.tensor([200.0, 4.0, 50.0, 100.0], dtype=torch.float32)

class TetrisDQN(nn.Module):
    def __init__(self, input_dim=4):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
        )

    def forward(self, x):
        return self.net(x / FEAT_SCALE)


class DQNAgent:
    def __init__(self, lr=1e-3, gamma=0.95, buffer_size=30000, batch_size=512):
        self.gamma = gamma
        self.batch_size = batch_size
        self.memory = deque(maxlen=buffer_size)

        self.model = TetrisDQN(input_dim=4)
        self.target_model = TetrisDQN(input_dim=4)
        self.sync_target()

        self.optimizer = optim.Adam(self.model.parameters(), lr=lr)
        self.criterion = nn.MSELoss()

        self.epsilon = 1.0
        self.epsilon_min = 0.01
        self.epsilon_decay = 0.996  # Decayed ONCE per episode now

    def sync_target(self):
        self.target_model.load_state_dict(self.model.state_dict())

    def remember(self, state, reward, next_state, done):
        self.memory.append((state, reward, next_state, done))

    def select_best_state(self, next_states_features):
        if random.random() < self.epsilon:
            return random.randrange(len(next_states_features))

        with torch.no_grad():
            x = torch.tensor(next_states_features, dtype=torch.float32)
            scores = self.model(x).squeeze(1)
            return int(torch.argmax(scores).item())

    def train_step(self):
        if len(self.memory) < self.batch_size:
            return None

        batch = random.sample(self.memory, self.batch_size)
        states, rewards, next_states, dones = zip(*batch)

        states_t = torch.tensor(states, dtype=torch.float32)
        rewards_t = torch.tensor(rewards, dtype=torch.float32).unsqueeze(1)
        next_states_t = torch.tensor(next_states, dtype=torch.float32)
        dones_t = torch.tensor(dones, dtype=torch.float32).unsqueeze(1)

        with torch.no_grad():
            target = rewards_t + self.gamma * self.target_model(next_states_t) * (1 - dones_t)

        prediction = self.model(states_t)
        loss = self.criterion(prediction, target)

        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

        return loss.item()

    def decay_epsilon(self):
        if self.epsilon > self.epsilon_min:
            self.epsilon *= self.epsilon_decay
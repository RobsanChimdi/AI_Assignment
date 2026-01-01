import numpy as np
import random
import matplotlib.pyplot as plt

class CliffWalkingEnv:
    def __init__(self, rows=4, cols=12):
        self.rows = rows
        self.cols = cols
        self.start = (rows - 1, 0)
        self.goal = (rows - 1, cols - 1)
        self.cliff = [(rows - 1, c) for c in range(1, cols - 1)]
        self.reset()

    def reset(self):
        self.agent_pos = self.start
        return self._state_index(self.agent_pos)

    def step(self, action):
        r, c = self.agent_pos

        if action == 0:     
            r -= 1
        elif action == 1:    
            r += 1
        elif action == 2:    
            c -= 1
        elif action == 3:    
            c += 1

        r = max(0, min(self.rows - 1, r))
        c = max(0, min(self.cols - 1, c))
        next_pos = (r, c)

        reward = -1
        done = False

        if next_pos in self.cliff:
            reward = -100
            next_pos = self.start
        elif next_pos == self.goal:
            reward = 10
            done = True

        self.agent_pos = next_pos
        return self._state_index(next_pos), reward, done

    def _state_index(self, pos):
        return pos[0] * self.cols + pos[1]


class SARSAAgent:
    def __init__(self, state_size, action_size,
                 alpha=0.1, gamma=0.99,
                 epsilon=1.0, epsilon_decay=0.995, epsilon_min=0.01):

        self.Q = np.random.uniform(low=-0.01, high=0.01,
                                   size=(state_size, action_size))
        self.alpha = alpha
        self.gamma = gamma
        self.epsilon = epsilon
        self.epsilon_decay = epsilon_decay
        self.epsilon_min = epsilon_min
        self.action_size = action_size

    def choose_action(self, state):
        if random.random() < self.epsilon:
            return random.randint(0, self.action_size - 1)
        return np.argmax(self.Q[state])

    def update(self, s, a, r, s_next, a_next):
        td_target = r + self.gamma * self.Q[s_next][a_next]
        td_error = td_target - self.Q[s][a]
        self.Q[s][a] += self.alpha * td_error

    def decay_epsilon(self):
        self.epsilon = max(self.epsilon_min,
                           self.epsilon * self.epsilon_decay)


def train_sarsa(episodes=5000):
    env = CliffWalkingEnv()
    agent = SARSAAgent(state_size=48, action_size=4)

    rewards = []

    for ep in range(episodes):
        state = env.reset()
        action = agent.choose_action(state)
        total_reward = 0

        for step in range(1000):
            next_state, reward, done = env.step(action)
            next_action = agent.choose_action(next_state)

            agent.update(state, action, reward, next_state, next_action)

            state, action = next_state, next_action
            total_reward += reward

            if done:
                break

        agent.decay_epsilon()
        rewards.append(total_reward)

    return rewards

if __name__ == "__main__":
    rewards = train_sarsa()

    plt.plot(rewards)
    plt.xlabel("Episode")
    plt.ylabel("Cumulative Reward")
    plt.title("SARSA on Cliff Walking Environment")
    plt.show()

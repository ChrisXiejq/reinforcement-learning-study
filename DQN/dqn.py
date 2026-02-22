"""
Double DQN implementation with PyTorch (modern framework)
适用于 Atari Breakout 环境
"""

import gymnasium as gym
from gymnasium.wrappers import RecordVideo

# 注册 ALE/Atari 环境（需先安装: pip install "gymnasium[atari, accept-rom-license]"）
try:
    import ale_py  # 导入后会自动向 gymnasium 注册 ALE 环境
except ImportError:
    pass

import itertools
import numpy as np
import os
import random
import sys

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.tensorboard import SummaryWriter

# 将项目根目录加入 sys.path，以便导入 custom_lib
_project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)

try:
    from custom_lib import plotting
except ModuleNotFoundError as e:
    print("Error importing plotting module:", e)
    plotting = None

from collections import namedtuple

EpisodeStats = namedtuple("EpisodeStats", ["episode_lengths", "episode_rewards"])

# 设备: MPS (Apple Silicon) > CUDA > CPU
device = torch.device(
    "mps" if torch.backends.mps.is_available() else
    "cuda" if torch.cuda.is_available() else
    "cpu"
)
print(f"Using device: {device}")

# Atari Actions: 0 (noop), 1 (fire), 2 (left) and 3 (right) are valid actions
VALID_ACTIONS = [0, 1, 2, 3]


class StateProcessor:
    """
    使用 NumPy/OpenCV 处理 Atari 原始图像，无 TensorFlow 依赖
    裁剪、转灰度、缩放至 84x84
    """
    def __init__(self):
        import importlib.util
        self._use_cv2 = importlib.util.find_spec("cv2") is not None

    def process(self, state: np.ndarray) -> np.ndarray:
        """
        Args:
            state: [210, 160, 3] Atari RGB 状态

        Returns:
            处理后的 [84, 84] 灰度状态
        """
        gray = np.dot(state[..., :3], [0.299, 0.587, 0.114]).astype(np.uint8)
        cropped = gray[34:194, 0:160]  # 裁剪至 160x160
        if self._use_cv2:
            import cv2  # noqa: PLC0415
            return cv2.resize(cropped, (84, 84), interpolation=cv2.INTER_NEAREST)
        from PIL import Image  # noqa: PLC0415
        img = Image.fromarray(cropped)
        return np.array(img.resize((84, 84), Image.NEAREST))


class DQN(nn.Module):
    """
    Q-Network: 3 层 CNN + 2 层全连接
    与 Nature DQN 论文架构一致
    """

    def __init__(self, n_actions: int):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(4, 32, kernel_size=8, stride=4),
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=4, stride=2),
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, stride=1),
            nn.ReLU(),
        )
        self.fc = nn.Sequential(
            nn.Flatten(),
            nn.Linear(7 * 7 * 64, 512),
            nn.ReLU(),
            nn.Linear(512, n_actions),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (N, 4, 84, 84)
        return self.fc(self.conv(x))


class QEstimator:
    """Q 值估计器，封装 DQN 网络和训练逻辑"""

    def __init__(self, n_actions: int, scope: str = "estimator", summaries_dir: str = None):
        self.scope = scope
        self.model = DQN(n_actions).to(device)
        self.optimizer = optim.RMSprop(
            self.model.parameters(), lr=0.00025, alpha=0.99, eps=1e-6
        )
        self.summary_writer = None
        if summaries_dir:
            summary_dir = os.path.join(summaries_dir, f"summaries_{scope}")
            os.makedirs(summary_dir, exist_ok=True)
            self.summary_writer = SummaryWriter(summary_dir)
        self._global_step = 0

    def predict(self, state: np.ndarray) -> np.ndarray:
        """预测 Q 值，state: (batch, 84, 84, 4) 或 (84, 84, 4)"""
        self.model.eval()
        with torch.no_grad():
            if state.ndim == 3:
                state = np.expand_dims(state, 0)
            # (N, H, W, C) -> (N, C, H, W)
            x = torch.from_numpy(state).float().to(device) / 255.0
            x = x.permute(0, 3, 1, 2)
            q = self.model(x)
        return q.cpu().numpy()

    def update(
        self, states: np.ndarray, actions: np.ndarray, targets: np.ndarray
    ) -> float:
        """执行一次梯度更新"""
        self.model.train()
        # (N, 84, 84, 4) -> (N, 4, 84, 84)
        x = torch.from_numpy(states).float().to(device) / 255.0
        x = x.permute(0, 3, 1, 2)
        actions_t = torch.from_numpy(actions).long().to(device)
        targets_t = torch.from_numpy(targets).float().to(device)

        q_values = self.model(x)
        q_selected = q_values.gather(1, actions_t.unsqueeze(1)).squeeze(1)
        loss = nn.functional.mse_loss(q_selected, targets_t)

        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        self._global_step += 1

        if self.summary_writer:
            self.summary_writer.add_scalar("loss", loss.item(), self._global_step)
            self.summary_writer.add_scalar(
                "max_q", q_values.max().item(), self._global_step
            )

        return loss.item()

    @property
    def global_step(self) -> int:
        return self._global_step


def copy_model_parameters(source: QEstimator, target: QEstimator):
    """将 source 的参数复制到 target"""
    target.model.load_state_dict(source.model.state_dict())


def make_epsilon_greedy_policy(estimator: QEstimator, nA: int):
    """创建 epsilon-greedy 策略"""

    def policy_fn(observation: np.ndarray, epsilon: float) -> np.ndarray:
        probs = np.ones(nA, dtype=float) * epsilon / nA
        q_values = estimator.predict(np.expand_dims(observation, 0))[0]
        best_action = np.argmax(q_values)
        probs[best_action] += 1.0 - epsilon
        return probs

    return policy_fn


def deep_q_learning(
    env,
    q_estimator: QEstimator,
    target_estimator: QEstimator,
    state_processor: StateProcessor,
    num_episodes: int,
    experiment_dir: str,
    replay_memory_size: int = 500000,
    replay_memory_init_size: int = 50000,
    update_target_estimator_every: int = 10000,
    discount_factor: float = 0.99,
    epsilon_start: float = 1.0,
    epsilon_end: float = 0.1,
    epsilon_decay_steps: int = 500000,
    batch_size: int = 32,
    record_video_every: int = 50,
):
    """
    Double DQN 训练主循环
    """

    Transition = namedtuple(
        "Transition", ["state", "action", "reward", "next_state", "done"]
    )

    replay_memory = []

    stats = (
        plotting.EpisodeStats(
            episode_lengths=np.zeros(num_episodes),
            episode_rewards=np.zeros(num_episodes),
        )
        if plotting
        else EpisodeStats(
            episode_lengths=np.zeros(num_episodes),
            episode_rewards=np.zeros(num_episodes),
        )
    )

    checkpoint_dir = os.path.join(experiment_dir, "checkpoints")
    monitor_path = os.path.join(experiment_dir, "monitor")
    os.makedirs(checkpoint_dir, exist_ok=True)
    os.makedirs(monitor_path, exist_ok=True)

    # 加载 checkpoint
    total_t = 0
    latest_ckpt = os.path.join(checkpoint_dir, "model.pt")
    if os.path.exists(latest_ckpt):
        print(f"Loading checkpoint {latest_ckpt}...")
        ckpt = torch.load(latest_ckpt, map_location=device, weights_only=True)
        q_estimator.model.load_state_dict(ckpt["q_model"])
        target_estimator.model.load_state_dict(ckpt["target_model"])
        total_t = ckpt.get("step", 0)

    epsilons = np.linspace(epsilon_start, epsilon_end, epsilon_decay_steps)
    policy = make_epsilon_greedy_policy(q_estimator, len(VALID_ACTIONS))

    # 预填充 replay memory
    print("Populating replay memory...")
    obs, _ = env.reset()
    state = state_processor.process(obs)
    state = np.stack([state] * 4, axis=2)  # (84, 84, 4)

    for i in range(replay_memory_init_size):
        epsilon = epsilons[min(total_t, epsilon_decay_steps - 1)]
        action_probs = policy(state, epsilon)
        action = np.random.choice(len(action_probs), p=action_probs)
        next_obs, reward, terminated, truncated, _ = env.step(VALID_ACTIONS[action])
        done = terminated or truncated
        next_state = state_processor.process(next_obs)
        next_state = np.append(
            state[:, :, 1:], np.expand_dims(next_state, 2), axis=2
        )
        replay_memory.append(Transition(state, action, reward, next_state, done))
        if done:
            obs, _ = env.reset()
            state = state_processor.process(obs)
            state = np.stack([state] * 4, axis=2)
        else:
            state = next_state

    # RecordVideo: 需要 render_mode="rgb_array"
    if record_video_every > 0:
        try:
            env = RecordVideo(
                env,
                video_folder=monitor_path,
                episode_trigger=lambda ep: ep % record_video_every == 0,
            )
        except Exception as e:
            print(f"RecordVideo 不可用，跳过录屏: {e}")

    for i_episode in range(num_episodes):
        # 保存 checkpoint
        torch.save(
            {
                "q_model": q_estimator.model.state_dict(),
                "target_model": target_estimator.model.state_dict(),
                "step": total_t,
            },
            latest_ckpt,
        )

        obs, _ = env.reset()
        state = state_processor.process(obs)
        state = np.stack([state] * 4, axis=2)
        loss = None

        for t in itertools.count():
            epsilon = epsilons[min(total_t, epsilon_decay_steps - 1)]

            if q_estimator.summary_writer:
                q_estimator.summary_writer.add_scalar("epsilon", epsilon, total_t)

            if total_t > 0 and total_t % update_target_estimator_every == 0:
                copy_model_parameters(q_estimator, target_estimator)
                print("\nCopied model parameters to target network.")

            print(
                f"\rStep {t} ({total_t}) @ Episode {i_episode + 1}/{num_episodes}, loss: {loss}",
                end="",
            )
            sys.stdout.flush()

            action_probs = policy(state, epsilon)
            action = np.random.choice(len(action_probs), p=action_probs)
            next_obs, reward, terminated, truncated, _ = env.step(VALID_ACTIONS[action])
            done = terminated or truncated
            next_state = state_processor.process(next_obs)
            next_state = np.append(
                state[:, :, 1:], np.expand_dims(next_state, 2), axis=2
            )

            if len(replay_memory) == replay_memory_size:
                replay_memory.pop(0)
            replay_memory.append(
                Transition(state, action, reward, next_state, done)
            )

            stats.episode_rewards[i_episode] += reward
            stats.episode_lengths[i_episode] = t

            samples = random.sample(replay_memory, batch_size)
            states_batch, action_batch, reward_batch, next_states_batch, done_batch = map(
                np.array, zip(*samples)
            )

            # Double DQN
            q_values_next = q_estimator.predict(next_states_batch)
            best_actions = np.argmax(q_values_next, axis=1)
            q_values_next_target = target_estimator.predict(next_states_batch)
            targets_batch = (
                reward_batch
                + np.invert(done_batch).astype(np.float32)
                * discount_factor
                * q_values_next_target[np.arange(batch_size), best_actions]
            )

            loss = q_estimator.update(states_batch, action_batch, targets_batch)

            if done:
                break

            state = next_state
            total_t += 1

        if q_estimator.summary_writer:
            q_estimator.summary_writer.add_scalar(
                "episode_reward", stats.episode_rewards[i_episode], total_t
            )
            q_estimator.summary_writer.add_scalar(
                "episode_length", stats.episode_lengths[i_episode], total_t
            )

        yield total_t, type(stats)(
            episode_lengths=stats.episode_lengths[: i_episode + 1],
            episode_rewards=stats.episode_rewards[: i_episode + 1],
        )

    return stats


if __name__ == "__main__":
    env = gym.make("ALE/Breakout-v5", render_mode="rgb_array")
    experiment_dir = os.path.abspath(f"./experiments/{env.spec.id}")

    q_estimator = QEstimator(
        n_actions=len(VALID_ACTIONS),
        scope="q",
        summaries_dir=experiment_dir,
    )
    target_estimator = QEstimator(
        n_actions=len(VALID_ACTIONS),
        scope="target_q",
    )
    copy_model_parameters(q_estimator, target_estimator)

    state_processor = StateProcessor()

    for t, stats in deep_q_learning(
        env,
        q_estimator=q_estimator,
        target_estimator=target_estimator,
        state_processor=state_processor,
        experiment_dir=experiment_dir,
        num_episodes=10000,
        replay_memory_size=500000,
        replay_memory_init_size=50000,
        update_target_estimator_every=10000,
        epsilon_start=1.0,
        epsilon_end=0.1,
        epsilon_decay_steps=500000,
        discount_factor=0.99,
        batch_size=32,
        record_video_every=50,
    ):
        print(f"\nEpisode Reward: {stats.episode_rewards[-1]}")

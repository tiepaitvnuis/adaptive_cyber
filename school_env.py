"""
school_env.py
Môi trường mạng trường học cho IRS-RL demo.
Không cần CybORG — tự implement hoàn toàn.
Obs space: Box(6,) values in {0,1,2}  →  0=clean, 1=alert/FP, 2=compromised
Action space: Discrete(7)  →  0=DoNothing, 1-6=Restore host[i-1]
"""
import numpy as np
import random

HOSTS = ["Admin_PC", "Teacher_PC", "Student_PC1", "Student_PC2", "File_Server", "Web_Server"]
HOST_WEIGHTS = {"Admin_PC": 2, "Teacher_PC": 2, "Student_PC1": 1,
                "Student_PC2": 1, "File_Server": 10, "Web_Server": 10}
SUBNET = {"Admin_PC": "Admin", "Teacher_PC": "Admin",
          "Student_PC1": "Student", "Student_PC2": "Student",
          "File_Server": "Server", "Web_Server": "Server"}

SPREAD_PROB      = 0.35
REENTRY_PROB     = 0.10
FALSE_POS_RATE   = 0.15
MAX_STEPS        = 200
DOWNTIME_MIN     = 3
DOWNTIME_MAX     = 5
RED_START_HOST   = "Student_PC1"


class SchoolScenarioGenerator:
    """Placeholder để app.py không lỗi import — không cần thiết."""
    pass


class SchoolIRSWrapper:
    """
    Môi trường Gymnasium-compatible cho PPO.
    observation_space: Box(shape=(6,), low=0, high=2, dtype=float32)
    action_space:      Discrete(7)   — 0=DoNothing, 1..6=Restore HOSTS[i-1]
    """

    def __init__(self, _cyborg_env=None):
        # Gymnasium spaces (lazy import để tránh lỗi nếu chưa cài)
        try:
            import gymnasium as gym
            self.observation_space = gym.spaces.Box(
                low=0.0, high=2.0, shape=(6,), dtype=np.float32)
            self.action_space = gym.spaces.Discrete(7)
        except ImportError:
            self.observation_space = None
            self.action_space = None

        self._reset_state()

    # ── internal helpers ────────────────────────────────────────────────────

    def _reset_state(self):
        self.compromised = set([RED_START_HOST])
        self.downtime    = {h: 0 for h in HOSTS}
        self.ages        = {h: (1 if h == RED_START_HOST else 0) for h in HOSTS}
        self.step_count  = 0

    def _make_obs(self):
        obs = np.zeros(6, dtype=np.float32)
        for i, h in enumerate(HOSTS):
            if self.downtime[h] > 0:
                obs[i] = 0.0          # host offline → no alert
            elif h in self.compromised:
                obs[i] = 2.0          # truly compromised
            else:
                # 15% chance of false-positive alert
                obs[i] = 1.0 if random.random() < FALSE_POS_RATE else 0.0
        return obs

    def _red_spread(self):
        if len(self.compromised) == 0:
            if random.random() < REENTRY_PROB:
                entry = random.choice(["Student_PC1", "Student_PC2"])
                if self.downtime[entry] == 0:
                    self.compromised.add(entry)
                    self.ages[entry] = 1
            return

        if random.random() < SPREAD_PROB:
            eligible = [h for h in HOSTS
                        if h not in self.compromised and self.downtime[h] == 0]
            if eligible:
                servers   = [h for h in eligible if SUBNET[h] == "Server"]
                has_stud  = any(SUBNET[h] == "Student" for h in self.compromised)
                pool      = servers if (has_stud and servers) else eligible
                target    = random.choice(pool)
                self.compromised.add(target)
                self.ages[target] = 1

    def _compute_reward(self, action):
        reward = -0.5   # step penalty
        if action == 0:
            all_clean = (len(self.compromised) == 0 and
                         all(self.downtime[h] == 0 for h in HOSTS))
            if all_clean:
                reward += 1.0
        else:
            h = HOSTS[action - 1]
            w = HOST_WEIGHTS[h]
            if self.downtime[h] > 0:
                reward -= 15.0      # invalid action
            elif h in self.compromised:
                reward += 5.0       # successful restore
                self.compromised.discard(h)
                self.ages[h] = 0
                self.downtime[h] = random.randint(DOWNTIME_MIN, DOWNTIME_MAX)
            else:
                reward -= 30.0      # wasted restore
                self.downtime[h] = random.randint(DOWNTIME_MIN, DOWNTIME_MAX)

        # per-host per-step reward
        for h in HOSTS:
            w = HOST_WEIGHTS[h]
            if self.downtime[h] > 0:
                reward -= 2.0 * w * 0.04
            elif h in self.compromised:
                age = self.ages.get(h, 1)
                reward -= 0.3 * np.exp(0.15 * age) * w * 0.08
            else:
                reward += 1.0 * w * 0.06

        return float(reward)

    # ── Gymnasium API ────────────────────────────────────────────────────────

    def reset(self, seed=None, options=None):
        self._reset_state()
        obs = self._make_obs()
        return obs, {}

    def step(self, action):
        action = int(action)
        reward = self._compute_reward(action)

        # tick downtime
        for h in HOSTS:
            if self.downtime[h] > 0:
                self.downtime[h] -= 1
            if h in self.compromised:
                self.ages[h] = self.ages.get(h, 0) + 1

        # red agent moves
        self._red_spread()

        self.step_count += 1
        obs       = self._make_obs()
        truncated = self.step_count >= MAX_STEPS
        terminated = False
        info = {
            "true_compromised": len(self.compromised),
            "step": self.step_count,
        }
        return obs, reward, terminated, truncated, info

    def render(self):
        pass

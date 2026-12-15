"""Tests Snake-AI : env deterministe, DQN smoke, coherence results/replay.
Lancer : projects/snake-ai/.venv/bin/python -m unittest discover -s projects/snake-ai
"""
import json
import pathlib
import sys
import unittest

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import numpy as np  # noqa: E402

from snake_env import SnakeEnv  # noqa: E402
from dqn import DQNAgent  # noqa: E402


class TestEnv(unittest.TestCase):
    def test_determinisme(self):
        a, b = SnakeEnv(seed=42), SnakeEnv(seed=42)
        self.assertEqual(a.snapshot(), b.snapshot())
        for act in [0, 0, 1, 0, 2, 0]:
            a.step(act)
            b.step(act)
            self.assertEqual(a.snapshot(), b.snapshot())

    def test_nourriture_hors_serpent(self):
        rng = np.random.default_rng(0)
        for seed in range(30):
            env = SnakeEnv(seed=seed)
            for _ in range(60):
                if env.food is not None:
                    self.assertNotIn(env.food, env.snake)
                _, _, done, _ = env.step(int(rng.integers(0, 3)))
                if done:
                    env.reset(seed=int(rng.integers(0, 10**6)))

    def test_features(self):
        f = SnakeEnv(seed=1).features()
        self.assertEqual(f.shape, (20,))
        self.assertTrue(np.all(np.isfinite(f)))

    def test_mur(self):
        env = SnakeEnv(seed=1)
        env.snake = [(9, 5), (8, 5), (7, 5)]
        env.direction = 0
        env.food = (0, 0)
        _, r, done, info = env.step(0)
        self.assertTrue(done)
        self.assertEqual(r, -10.0)
        self.assertTrue(info["died"])

    def test_manger(self):
        env = SnakeEnv(seed=1)
        env.snake = [(5, 5), (4, 5), (3, 5)]
        env.direction = 0
        env.food = (6, 5)
        _, r, done, info = env.step(0)
        self.assertEqual(r, 10.0)
        self.assertTrue(info["ate"])
        self.assertEqual(env.score, 1)
        self.assertEqual(len(env.snake), 4)
        self.assertNotIn(env.food, env.snake)

    def test_auto_collision(self):
        env = SnakeEnv(seed=1)
        env.snake = [(5, 5), (4, 5), (4, 6), (5, 6)]
        env.direction = 2
        env.food = (0, 0)
        _, r, done, info = env.step(0)
        self.assertTrue(done)
        self.assertTrue(info["died"])

    def test_troncature(self):
        env = SnakeEnv(seed=1, max_steps=1)
        _, _, done, info = env.step(0)
        self.assertTrue(done)
        self.assertTrue(info.get("truncated"))
        self.assertFalse(info["died"])


class TestDQN(unittest.TestCase):
    def test_act_greedy(self):
        s = SnakeEnv(seed=2).features()
        a1, a2 = DQNAgent(seed=7), DQNAgent(seed=7)
        self.assertEqual(a1.act(s, greedy=True), a2.act(s, greedy=True))
        self.assertIn(a1.act(s, greedy=True), (0, 1, 2))

    def test_epsilon(self):
        ag = DQNAgent(seed=0, eps_decay_steps=100)
        vals = []
        for sd in (0, 50, 100):
            ag.steps_done = sd
            vals.append(ag.epsilon())
        self.assertEqual(vals[0], 1.0)
        self.assertAlmostEqual(vals[1], 0.525)
        self.assertAlmostEqual(vals[2], 0.05)

    def test_learn_smoke(self):
        ag = DQNAgent(seed=0, batch=16, target_update=3)
        env = SnakeEnv(seed=3)
        s = env.reset()
        rng = np.random.default_rng(1)
        for _ in range(40):
            a = int(rng.integers(0, 3))
            ns, r, d, _ = env.step(a)
            ag.remember(s, a, r, ns, d)
            s = ns
            if d:
                s = env.reset(seed=int(rng.integers(0, 10**6)))
        loss = ag.learn()
        self.assertIsInstance(loss, float)
        self.assertTrue(np.isfinite(loss))
        while ag.learn_steps < 3:
            ag.learn()
        for w1, w2 in zip(ag.online.W, ag.target.W):
            self.assertTrue(np.allclose(w1, w2))

    def test_buffer(self):
        ag = DQNAgent(seed=0, buffer_capacity=5)
        s = np.zeros(20, dtype=np.float32)
        for _ in range(8):
            ag.remember(s, 0, 0.0, s, False)
        self.assertEqual(len(ag.buffer), 5)


class TestArtefacts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.res = json.loads((HERE / "results.json").read_text())
        cls.rep = json.loads((HERE / "replay_best.json").read_text())

    def test_results(self):
        r = self.res
        self.assertEqual(len(r["history"]), 1000)
        self.assertEqual([e["episode"] for e in r["evals"]], list(range(50, 1001, 50)))
        self.assertEqual(r["best_greedy_score"], max(e["greedy_max"] for e in r["evals"]))
        self.assertEqual(r["config"]["episodes"], 1000)
        self.assertEqual(r["config"]["grid"], 10)
        h = [x["score"] for x in r["history"]]
        self.assertGreater(sum(h[-100:]) / 100, sum(h[:100]) / 100 + 5)
        self.assertGreater(r["evals"][-1]["greedy_mean"], 10 * r["random_baseline_mean"])

    def test_replay(self):
        fr = self.rep["frames"]
        self.assertEqual(len(fr), 301)
        self.assertEqual(self.rep["score"], self.res["best_greedy_score"])
        prev_head, prev_score = None, 0
        for f in fr:
            s = [tuple(c) for c in f["snake"]]
            self.assertEqual(len(s), f["score"] + 3)
            self.assertGreaterEqual(f["score"], prev_score)
            prev_score = f["score"]
            if f["food"] is not None:
                self.assertNotIn(tuple(f["food"]), s)
            for c in s:
                self.assertTrue(0 <= c[0] < 10 and 0 <= c[1] < 10)
            for a, b in zip(s, s[1:]):
                self.assertEqual(abs(a[0] - b[0]) + abs(a[1] - b[1]), 1)
            if prev_head is not None:
                self.assertEqual(abs(s[0][0] - prev_head[0]) + abs(s[0][1] - prev_head[1]), 1)
            prev_head = s[0]
        self.assertEqual(fr[-1]["score"], self.rep["score"])


if __name__ == "__main__":
    unittest.main()

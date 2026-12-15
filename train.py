"""Entrainement du DQN sur SnakeEnv.

- Reward shaping: +0.1 * (distance_avant - distance_apres) vers la nourriture
  (sauf quand on mange ou on meurt, pour eviter de penaliser la nouvelle pomme)
- Baseline: agent aleatoire (200 episodes)
- Evaluation greedy (epsilon=0) tous les 50 episodes sur 20 seeds fixes
- Enregistre la meilleure partie greedy -> replay_best.json
- Sorties: results.json (courbes) + replay_best.json (trajectoire)
"""
import argparse
import json
import os
import time

import numpy as np

from snake_env import SnakeEnv
from dqn import DQNAgent


def run_random_episode(env):
    state = env.reset()
    rng = np.random.default_rng()
    total = 0
    while True:
        action = int(rng.integers(0, 3))
        state, reward, done, info = env.step(action)
        total += reward
        if done:
            return info["score"], total


def run_greedy_episode(env, agent, record=False):
    state = env.reset()
    frames = [env.snapshot()] if record else None
    while True:
        action = agent.act(state, greedy=True)
        state, reward, done, info = env.step(action)
        if record:
            frames.append(env.snapshot())
        if done:
            return info["score"], frames


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=800)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out-dir", default=".")
    args = ap.parse_args()

    t0 = time.time()
    np.random.seed(args.seed)

    # --- Baseline aleatoire ---
    env_r = SnakeEnv(seed=123)
    rand_scores = []
    for ep in range(200):
        env_r.reset(seed=1000 + ep)
        s, _ = run_random_episode(env_r)
        rand_scores.append(s)
    random_mean = float(np.mean(rand_scores))
    print(f"[baseline] aleatoire: {random_mean:.2f} pommes/episode (200 eps)", flush=True)

    # --- Entrainement DQN ---
    agent = DQNAgent(seed=args.seed)
    env = SnakeEnv(seed=args.seed)
    history = []
    evals = []
    best_greedy_score = -1
    best_frames = None
    loss_ema = None

    for ep in range(1, args.episodes + 1):
        state = env.reset(seed=args.seed * 100000 + ep)
        done = False
        ep_return = 0.0
        ep_steps = 0
        while not done:
            prev_dist = env.manhattan_to_food()
            action = agent.act(state)
            next_state, reward, done, info = env.step(action)
            if info.get("ate") or info.get("died"):
                shaped = reward
            else:
                shaped = reward + 0.1 * (prev_dist - env.manhattan_to_food())
            agent.remember(state, action, shaped, next_state, done)
            loss = agent.learn()
            if loss is not None:
                loss_ema = loss if loss_ema is None else 0.99 * loss_ema + 0.01 * loss
            ep_return += shaped
            ep_steps += 1
            state = next_state
        history.append({
            "episode": ep,
            "score": info["score"],
            "steps": ep_steps,
            "return": round(ep_return, 2),
            "epsilon": round(agent.epsilon(), 3),
            "loss": round(loss_ema, 4) if loss_ema is not None else None,
        })
        if ep % 50 == 0 or ep == args.episodes:
            eval_scores = []
            for i in range(20):
                env.reset(seed=90000 + i)
                s, frames = run_greedy_episode(env, agent, record=True)
                eval_scores.append(s)
                if s > best_greedy_score:
                    best_greedy_score = s
                    best_frames = frames
            eval_mean = float(np.mean(eval_scores))
            evals.append({"episode": ep, "greedy_mean": round(eval_mean, 2),
                          "greedy_max": max(eval_scores)})
            print(f"[ep {ep}] train_score={info['score']} eps={agent.epsilon():.3f} "
                  f"loss_ema={loss_ema:.3f} | greedy_mean={eval_mean:.2f} "
                  f"greedy_max={max(eval_scores)} | t={time.time()-t0:.0f}s", flush=True)

    # --- Sauvegarde ---
    results = {
        "config": {"episodes": args.episodes, "seed": args.seed,
                   "grid": 10, "max_steps": 300, "hidden": [64, 64],
                   "gamma": agent.gamma, "lr": agent.lr, "batch": agent.batch},
        "random_baseline_mean": round(random_mean, 3),
        "history": history,
        "evals": evals,
        "best_greedy_score": best_greedy_score,
        "train_seconds": round(time.time() - t0, 1),
    }
    with open(os.path.join(args.out_dir, "results.json"), "w") as f:
        json.dump(results, f)
    with open(os.path.join(args.out_dir, "replay_best.json"), "w") as f:
        json.dump({"score": best_greedy_score, "frames": best_frames}, f)
    print(f"[done] best_greedy={best_greedy_score} (random={random_mean:.2f}) "
          f"en {time.time()-t0:.0f}s -> results.json + replay_best.json", flush=True)


if __name__ == "__main__":
    main()

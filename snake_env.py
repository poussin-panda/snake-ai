"""Environnement Snake headless pour apprentissage par renforcement.

Grille 10x10, actions relatives (0=tout droit, 1=gauche, 2=droite),
features d'etat compactes (20 dims) lisibles par un petit MLP.
Recompenses de base: +10 manger, -10 mourir, 0 sinon.
Le shaping (distance a la nourriture) est ajoute dans train.py.
"""
import random

import numpy as np

# Directions absolues: 0=est, 1=sud, 2=ouest, 3=nord (y vers le bas, coords ecran)
DIRS = [(1, 0), (0, 1), (-1, 0), (0, -1)]


class SnakeEnv:
    def __init__(self, size=10, max_steps=300, seed=None):
        self.size = size
        self.max_steps = max_steps
        self.rng = random.Random(seed)
        self.reset()

    def reset(self, seed=None):
        if seed is not None:
            self.rng = random.Random(seed)
        mid = self.size // 2
        # Serpent horizontal de longueur 3, tete a droite, cap est
        self.snake = [(mid, mid), (mid - 1, mid), (mid - 2, mid)]
        self.direction = 0
        self.score = 0
        self.steps = 0
        self.done = False
        self._place_food()
        return self.features()

    def _place_food(self):
        body = set(self.snake)
        free = [(x, y) for x in range(self.size) for y in range(self.size)
                if (x, y) not in body]
        if not free:
            self.food = None
            return
        self.food = self.rng.choice(free)

    def _turn(self, action):
        if action == 1:  # gauche
            return (self.direction - 1) % 4
        if action == 2:  # droite
            return (self.direction + 1) % 4
        return self.direction

    def step(self, action):
        """action: 0 tout droit, 1 gauche, 2 droite. Retourne (features, reward, done, info)."""
        self.direction = self._turn(action)
        dx, dy = DIRS[self.direction]
        hx, hy = self.snake[0]
        nh = (hx + dx, hy + dy)
        self.steps += 1
        # Collision mur
        if not (0 <= nh[0] < self.size and 0 <= nh[1] < self.size):
            self.done = True
            return self.features(), -10.0, True, {"score": self.score, "ate": False, "died": True}
        eating = (nh == self.food)
        # Collision corps (la queue bouge sauf si on mange)
        body = self.snake if eating else self.snake[:-1]
        if nh in body:
            self.done = True
            return self.features(), -10.0, True, {"score": self.score, "ate": False, "died": True}
        self.snake.insert(0, nh)
        if eating:
            self.score += 1
            self._place_food()
            reward = 10.0
        else:
            self.snake.pop()
            reward = 0.0
        if self.steps >= self.max_steps:
            self.done = True
            return self.features(), reward, True, {"score": self.score, "ate": eating, "died": False, "truncated": True}
        return self.features(), reward, False, {"score": self.score, "ate": eating, "died": False}

    def manhattan_to_food(self):
        if self.food is None:
            return 0
        hx, hy = self.snake[0]
        return abs(self.food[0] - hx) + abs(self.food[1] - hy)

    def features(self):
        """20 features:
        [danger_front, danger_left, danger_right,
         danger_front2, danger_left2, danger_right2,
         food_front, food_left, food_right,
         heading_est, heading_sud, heading_ouest, heading_nord,
         dist_food_norm, dx_food_norm, dy_food_norm,
         mur_est, mur_ouest, mur_sud, mur_nord]
        """
        hx, hy = self.snake[0]
        dx, dy = DIRS[self.direction]
        left_vec = (dy, -dx)   # rotation CCW ecran: est->nord
        right_vec = (-dy, dx)  # est->sud
        body = set(self.snake[1:])

        def danger(vec, dist):
            cx, cy = hx + vec[0] * dist, hy + vec[1] * dist
            if not (0 <= cx < self.size and 0 <= cy < self.size):
                return 1.0
            return 1.0 if (cx, cy) in body else 0.0

        fx, fy = self.food if self.food is not None else (hx, hy)
        to_food = (fx - hx, fy - hy)
        f_comp = to_food[0] * dx + to_food[1] * dy
        l_comp = to_food[0] * left_vec[0] + to_food[1] * left_vec[1]
        heading = [0.0] * 4
        heading[self.direction] = 1.0
        s = float(self.size)
        feats = [
            danger((dx, dy), 1), danger(left_vec, 1), danger(right_vec, 1),
            danger((dx, dy), 2), danger(left_vec, 2), danger(right_vec, 2),
            1.0 if f_comp > 0 else 0.0,
            1.0 if l_comp > 0 else 0.0,
            1.0 if l_comp < 0 else 0.0,
            *heading,
            self.manhattan_to_food() / (2 * s),
            (fx - hx) / s,
            (fy - hy) / s,
            hx / s, (s - 1 - hx) / s, hy / s, (s - 1 - hy) / s,
        ]
        return np.array(feats, dtype=np.float32)

    def snapshot(self):
        """Etat serialisable pour le replay visuel."""
        return {
            "snake": [[x, y] for x, y in self.snake],
            "food": [self.food[0], self.food[1]] if self.food else None,
            "dir": self.direction,
            "score": self.score,
        }

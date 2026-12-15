"""Goal-conditioned Fetch tasks. The scripted controller is a baseline, not a success label."""
import os
import sys

import numpy as np

from .contract import observation

TASKS = {
    'FetchReach-v4': 'Move the gripper to the target.',
    'FetchPush-v4': 'Push the block to the target.',
    'FetchPickAndPlace-v4': 'Pick up the block and move it to the target.',
    'FetchSlide-v4': 'Slide the puck to the target.',
}


def make(gym, name, size):
    if sys.platform.startswith('linux'):
        os.environ.setdefault('MUJOCO_GL', 'egl')
    try:
        import gymnasium_robotics
    except ImportError as exc:
        raise ValueError('Install gymnasium-robotics==1.4.2 and mujoco==3.3.7 in the Studio environment') from exc
    gym.register_envs(gymnasium_robotics)
    return gym.make(name, render_mode='rgb_array', width=size, height=size)


class Controller:
    def __init__(self, name):
        self.name = name
        self.phase = 0

    def observe(self, frame, value):
        state = value['observation']
        goal = value['desired_goal']
        grip = state[:3]
        target = goal
        fingers = 0.
        if self.name == 'FetchPickAndPlace-v4':
            block = value['achieved_goal']
            if self.phase == 0 and np.linalg.norm(grip - block - [0, 0, .09]) < .02:
                self.phase = 1
            if self.phase == 1 and np.linalg.norm(grip - block) < .02:
                self.phase = 2
            if self.phase == 2 and state[9] < .032:
                self.phase = 3
            target = block + [0, 0, .09] if self.phase == 0 else block if self.phase < 3 else goal
            fingers = 1. if self.phase < 2 else -1.
        elif self.name in ('FetchPush-v4', 'FetchSlide-v4'):
            block = value['achieved_goal']
            direction = goal - block
            direction[2] = 0
            direction /= max(np.linalg.norm(direction), 1e-6)
            behind = block - .085 * direction
            if self.phase == 0 and np.linalg.norm(grip[:2] - behind[:2]) < .015:
                self.phase = 1
            if self.phase == 1 and np.linalg.norm(grip - behind) < .015:
                self.phase = 2
            target = behind + [0, 0, .10] if self.phase == 0 else behind if self.phase == 1 else goal
            if self.phase == 2:
                target = block + .02 * direction
                if np.linalg.norm(goal - block) < .04:
                    target = grip
        delta = (target - grip) * 12
        action = (delta / max(1., np.abs(delta).max())).tolist() + [fingers]
        # Include the target so the same pose can map to different actions.
        return observation(frame, np.concatenate([state, goal]).tolist(), action)

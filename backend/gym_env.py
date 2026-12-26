"""Gym-style environment for WorldForge (Member C).
A program (for example a reinforcement learning agent) can use it
without the screen and without Gemini:

    env = WorldForgeEnv()
    observation, info = env.reset()
    observation, reward, terminated, truncated, info = env.step("MOVE_FORWARD", {"distance": 2})
"""
from state_manager import apply_action

START_STATE = {"x": 0, "y": 0, "direction": "NORTH", "holding": None}


class WorldForgeEnv:
    # The actions an agent can use
    actions = ["MOVE_FORWARD", "MOVE_BACKWARD", "TURN_LEFT", "TURN_RIGHT",
               "PICK_OBJECT", "DROP_OBJECT", "STOP"]

    def __init__(self, max_steps=100):
        self.max_steps = max_steps
        self.state = dict(START_STATE)
        self.steps = 0

    def reset(self):
        """Start again. Gives the first observation and an info dictionary."""
        self.state = dict(START_STATE)
        self.steps = 0
        return dict(self.state), {}

    def step(self, action, parameters=None):
        """Do one action.
        Gives: observation, reward, terminated, truncated, info."""
        self.steps += 1   # every step call counts, also a failed one
        action = action.strip().upper()
        info = {"action": action}
        reward = 0.0   # no reward rule yet (to be agreed with Member 1)

        if action not in self.actions:
            info["error"] = f"Unknown action. Allowed actions: {self.actions}"
            reward = -1.0
        else:
            try:
                self.state = apply_action(self.state, action, parameters or {})
            except ValueError as error:
                info["error"] = str(error)
                reward = -1.0   # the action was not possible

        terminated = False                      # the world has no goal yet
        truncated = self.steps >= self.max_steps  # too many steps
        return dict(self.state), reward, terminated, truncated, info
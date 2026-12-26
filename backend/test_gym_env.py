"""Tests for the Gym-style environment.  Run:  python test_gym_env.py"""
from gym_env import WorldForgeEnv

passed = 0
failed = 0


def check(name, condition):
    global passed, failed
    if condition:
        passed += 1
        print("PASS:", name)
    else:
        failed += 1
        print("FAIL:", name)


env = WorldForgeEnv(max_steps=5)
observation, info = env.reset()
check("reset gives the start state",
      observation == {"x": 0, "y": 0, "direction": "NORTH", "holding": None})

observation, reward, terminated, truncated, info = env.step("MOVE_FORWARD", {"distance": 2})
check("step moves the robot (y = -2)", observation["y"] == -2)
check("step gives reward 0 for a good action", reward == 0.0)
check("step is not terminated or truncated yet", terminated is False and truncated is False)

observation, reward, _, _, info = env.step("FLY")
check("unknown action gives reward -1 and an error", reward == -1.0 and "error" in info)
check("unknown action does not change the state", observation["y"] == -2)

observation, reward, _, _, info = env.step("DROP_OBJECT")
check("impossible action gives reward -1 and an error", reward == -1.0 and "error" in info)

for _ in range(3):
    observation, reward, terminated, truncated, info = env.step("TURN_LEFT")
check("after max_steps, truncated is True", truncated is True)

observation, info = env.reset()
check("reset clears the steps", observation["y"] == 0 and env.steps == 0)

first = WorldForgeEnv()
second = WorldForgeEnv()
first.step("MOVE_FORWARD", {"distance": 3})
check("two environments do not share state", second.state["y"] == 0)

print()
print(f"Result: {passed} passed, {failed} failed")

"""Backend tests for WorldForge (Member C).
These tests use Member 1's apply_action() only.
They do not need the server, the internet or the Gemini key.
Run:  python test_backend.py
"""
import time
from state_manager import apply_action

START = {"x": 0, "y": 0, "direction": "NORTH", "holding": None}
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


# ---------- Test 1: Turn Left and Turn Right (controllability) ----------
left_expected = {"NORTH": "WEST", "WEST": "SOUTH", "SOUTH": "EAST", "EAST": "NORTH"}
right_expected = {"NORTH": "EAST", "EAST": "SOUTH", "SOUTH": "WEST", "WEST": "NORTH"}

for direction, expected in left_expected.items():
    state = dict(START, direction=direction)
    result = apply_action(state, "TURN_LEFT")
    check(f"Turn Left from {direction} gives {expected}", result["direction"] == expected)

for direction, expected in right_expected.items():
    state = dict(START, direction=direction)
    result = apply_action(state, "TURN_RIGHT")
    check(f"Turn Right from {direction} gives {expected}", result["direction"] == expected)

# Same input must always give the same output (deterministic)
results = {apply_action(START, "TURN_LEFT")["direction"] for _ in range(100)}
check("Turn Left gives the same answer 100 times", results == {"WEST"})

state = START
for _ in range(4):
    state = apply_action(state, "TURN_LEFT")
check("4 left turns return to the start direction", state["direction"] == "NORTH")

check("Left and right are different",
      apply_action(START, "TURN_LEFT")["direction"]
      != apply_action(START, "TURN_RIGHT")["direction"])

# ---------- Test 2: Move rules ----------
check("Move forward 2 (north) gives y = -2",
      apply_action(START, "MOVE_FORWARD", {"distance": 2})["y"] == -2)
check("Move backward 3 (north) gives y = 3",
      apply_action(START, "MOVE_BACKWARD", {"distance": 3})["y"] == 3)
east = dict(START, direction="EAST")
check("Move forward 4 (east) gives x = 4",
      apply_action(east, "MOVE_FORWARD", {"distance": 4})["x"] == 4)
check("The old state is not changed",
      START == {"x": 0, "y": 0, "direction": "NORTH", "holding": None})

# ---------- Test 3: 30 actions in a row (coherence) ----------
state = dict(START)
state = apply_action(state, "PICK_OBJECT", {"object_name": "box"})
actions = [
    ("MOVE_FORWARD", {"distance": 1}),
    ("TURN_RIGHT", {}),
    ("MOVE_FORWARD", {"distance": 2}),
    ("TURN_LEFT", {}),
    ("MOVE_BACKWARD", {"distance": 1}),
    ("STOP", {}),
]
count = 1
coherent = True
while count < 30:
    for action, parameters in actions:
        if count >= 30:
            break
        state = apply_action(state, action, parameters)
        count += 1
        if state["holding"] != "box":
            coherent = False
check("30 actions in a row: the robot keeps holding the box", coherent)
check("30 actions in a row: the state has all 4 keys",
      set(state) == {"x", "y", "direction", "holding"})
check("30 actions in a row: the direction is valid",
      state["direction"] in ["NORTH", "EAST", "SOUTH", "WEST"])

# ---------- Test 4: Errors ----------
def gives_error(state, action, parameters=None):
    try:
        apply_action(state, action, parameters)
    except ValueError:
        return True
    return False

holding = dict(START, holding="box")
check("Pick twice gives an error", gives_error(holding, "PICK_OBJECT"))
check("Drop with empty hands gives an error", gives_error(START, "DROP_OBJECT"))
check("Negative distance gives an error",
      gives_error(START, "MOVE_FORWARD", {"distance": -1}))
check("Unknown action gives an error", gives_error(START, "FLY"))

# ---------- Test 5: Speed ----------
begin = time.perf_counter()
for _ in range(1000):
    apply_action(START, "MOVE_FORWARD", {"distance": 1})
average_ms = (time.perf_counter() - begin) * 1000 / 1000
check(f"Simulation is fast (average {average_ms:.4f} ms per action)", average_ms < 15)

print()
print(f"Result: {passed} passed, {failed} failed")
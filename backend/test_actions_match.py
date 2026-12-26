"""Checks that the actions in main.py match the actions in state_manager.py.
Run:  python test_actions_match.py
"""
import main
from state_manager import apply_action

START = {"x": 0, "y": 0, "direction": "NORTH", "holding": None}
PARAMETERS = {"MOVE_FORWARD": {"distance": 1}, "MOVE_BACKWARD": {"distance": 1},
              "PICK_OBJECT": {"object_name": "box"}}
HOLDING = dict(START, holding="box")

failed = 0
for action in main.ALLOWED_ACTIONS:
    state = HOLDING if action == "DROP_OBJECT" else START
    try:
        apply_action(state, action, PARAMETERS.get(action, {}))
        print("PASS:", action, "is supported by state_manager")
    except ValueError as error:
        failed += 1
        print("FAIL:", action, "->", error)

print()
print("state_lock exists in main.py:", hasattr(main, "state_lock"))
print(f"Result: {len(main.ALLOWED_ACTIONS) - failed} of {len(main.ALLOWED_ACTIONS)} actions match")
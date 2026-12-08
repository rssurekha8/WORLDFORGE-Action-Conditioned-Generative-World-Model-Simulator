
from genai_module.action_processor import process_action

test_instructions = [
    "Move forward by 2 steps",
    "Turn left",
    "Pick up the red box",
    "Do something impossible"
]

for instruction in test_instructions:
    print("\nUser instruction:", instruction)

    result = process_action(instruction)

    print("WorldForge command:")
    print(result)

from genai_module.action_processor import process_action

test_cases = [
    "Move forward",
    "Pick it up",
    "Turn",
    "Do something"
]

for instruction in test_cases:
    print("\nUser instruction:", instruction)
    result = process_action(instruction)
    print("WorldForge response:", result)

from genai_module.action_processor import process_action


action_history = []

instructions = [
    "Move forward by 2 steps",
    "Now turn left",
    "Move forward again"
]

for instruction in instructions:
    print("\nUser instruction:", instruction)

    result = process_action(
        instruction,
        action_history=action_history
    )

    print("WorldForge command:", result)

    if result["valid"]:
        action_history.append({
            "action": result["action"],
            "parameters": result["parameters"],
            "explanation": result["explanation"]
        })

print("\nFinal Action History:")
print(action_history)
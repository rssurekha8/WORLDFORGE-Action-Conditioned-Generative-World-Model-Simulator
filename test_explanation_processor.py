
from genai_module.explanation_processor import (
    generate_simulation_explanation
)

result = generate_simulation_explanation(
    action="MOVE_FORWARD",
    parameters={"distance": 2},
    environment_result="The robot moved from position (0, 0) to (0, 2)."
)

print("WorldForge Simulation Explanation:")
print(result)

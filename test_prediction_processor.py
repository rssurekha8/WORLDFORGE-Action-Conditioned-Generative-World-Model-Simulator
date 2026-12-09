from genai_module.prediction_processor import predict_environment_changes


print("TEST 1: MOVE_FORWARD")

result = predict_environment_changes(
    action="MOVE_FORWARD",
    parameters={"distance": 2}
)

print("\nWorldForge Environment Prediction:")
print(result)


print("\nTEST 2: Invalid Action")

invalid_result = predict_environment_changes(
    action="FLY",
    parameters={}
)

print("\nInvalid Action Result:")
print(invalid_result)
from genai_module.prediction_processor import predict_environment_changes

TEST_CASES = [
    ("MOVE_FORWARD", {"distance": 2}),
    ("MOVE_BACKWARD", {"distance": 2}),
    ("TURN_LEFT", {}),
    ("TURN_RIGHT", {}),
    ("PICK_OBJECT", {"object_name": "red box"}),
    ("DROP_OBJECT", {}),
    ("STOP", {}),
]

print("WORLD FORGE ENVIRONMENT PREDICTION TESTS")

passed = 0

for action, parameters in TEST_CASES:
    print(f"\nTesting: {action}")
    result = predict_environment_changes(action, parameters)

    failed = (
        not result
        or result.startswith("Prediction generation failed:")
        or result.startswith("Gemini service is temporarily busy")
        or result == "Unable to generate environment prediction."
    )

    if not failed:
        print("PASSED")
        print(result)
        passed += 1
    else:
        print("FAILED")
        print(result)

print("\nTesting invalid action")
result = predict_environment_changes("FLY", {})
assert result == "Invalid or unsupported simulation action."
print("PASSED")

print("\nTesting invalid parameters")
result = predict_environment_changes("MOVE_FORWARD", [])
assert result == "Invalid action parameters."
print("PASSED")

print(f"\nVALID PREDICTIONS: {passed}/7")
print("VALIDATION TESTS: 2/2")

assert passed == 7, "One or more environment prediction tests failed."

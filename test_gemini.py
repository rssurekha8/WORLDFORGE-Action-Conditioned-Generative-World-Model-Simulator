from genai_module.gemini_client import generate_response

try:
    answer = generate_response("Say Hello to WorldForge in one sentence.")
    print("Gemini API connected successfully!")
    print("Gemini response:", answer)

except Exception as error:
    print("Gemini API test failed:")
    print(error)
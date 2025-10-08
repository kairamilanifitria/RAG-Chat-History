import os
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()

client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

MODEL_NAME = "gpt-4o-mini"

def generate_summary(text: str) -> str:
    try:
        print("\n===== Summary Input =====\n")
        print(text)
        response = client.chat.completions.create(
            model=MODEL_NAME,
            messages=[
                {"role": "system", "content": "You are a helpful assistant that summarizes multi-turn chats."},
                {"role": "user", "content": text},
            ],
            temperature=0.3,
            max_tokens=256,
        )
        result = response.choices[0].message.content.strip()
        print("\n===== Summary Output =====\n")
        print(result)
        return result
    except Exception as e:
        return f"[Summary Error: {e}]"


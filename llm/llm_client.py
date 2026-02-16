# llm_client.py


from openai import OpenAI
from .llm_reasoner import build_llm_prompt

client = OpenAI(
api_key="AIzaSyAic9vwbOawKMB9NUg-oo_zHk8lAsQ1sbU",
base_url="https://generativelanguage.googleapis.com/v1beta/openai/")



def run_llm_reasoning(symptoms, labs, ml_predictions):
    prompt = build_llm_prompt(symptoms, labs, ml_predictions)

    response = client.chat.completions.create(
        model="gemini-2.5-flash",
        messages=[
            {"role": "system", "content": "You are a safe medical reasoning assistant."},
            {"role": "user", "content": prompt}
        ],
        temperature=0.2
    )

    return response.choices[0].message.content
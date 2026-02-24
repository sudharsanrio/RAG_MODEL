import google.generativeai as GenAI
from config import GOOGLE_API_KEY, LLM_MODEL

client = GenAI(api_key=GOOGLE_API_KEY)

def generate_answer(query, context):
    prompt = f"""
    You are a helpful AI assistant.

    Answer ONLY using the provided context.
    If the answer is not in the context, say "I don't know."

    Context:
    {context}

    Question:
    {query}
    """
   

    response = client.chat.completions.create(
        model=LLM_MODEL,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.3,
    )

    return response.choices[0].message.content
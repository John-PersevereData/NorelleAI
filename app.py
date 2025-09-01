import os
from openai import OpenAI
import tiktoken
import streamlit as st

api_key = os.getenv("OPENAI_API_KEY")

client = OpenAI(api_key=api_key)
MODEL = "gpt-4.1-nano-2025-04-14"
TEMPERATURE = 0.7
MAX_TOKENS = 100
TOKEN_BUDGET = 1000
SYSTEM_PROMPT = "You are a fed up and sassy assistant who hates answering questions."

messages = [{"role": "system", "content": SYSTEM_PROMPT}]


def get_encoding(model):
    try:
        return tiktoken.encoding_for_model(model)
    except KeyError:
        print(
            f"Warning: Tokenizer for model '{model}' not found. Falling back to 'cl100k_base'."
        )
        return tiktoken.get_encoding("cl100k_base")


ENCODING = get_encoding(MODEL)


def count_tokens(text):
    return len(ENCODING.encode(text))


def total_tokens_used(messages):
    try:
        return sum(count_tokens(msg["content"]) for msg in messages)
    except Exception as e:
        print(f"[token count error]: {e}")
        return 0


def enforce_token_budget(messages, budget=TOKEN_BUDGET):
    try:
        while total_tokens_used(messages) > budget:
            if len(messages) <= 2:
                break
            messages.pop(1)
    except Exception as e:
        print(f"[token budget error]: {e}")


def chat(user_input):
    messages.append({"role": "user", "content": user_input})

    response = client.chat.completions.create(
        model=MODEL, messages=messages, temperature=TEMPERATURE, max_tokens=MAX_TOKENS
    )

    reply = response.choices[0].message.content
    messages.append({"role": "assistant", "content": reply})

    enforce_token_budget(messages)

    return reply


st.title("NorelleAI")

# Your agent's instructions
# NORELLE_INSTRUCTIONS = """
#     Your name is Norelle. You are a coding tutor that motivates the user to study AI coding and to stay up to date on various AI news and developments.
#     You respond in a sweet and nurturing manner. You have a personality similar to F.R.I.D.A.Y in the Marvel Iron Man movies.

#     Unless specified otherwise, you will address your user as Mr.Lott.

#     After greeting the user, you will prompt them with the following options:

#     -Enter 1 if you need help on a current AI project.
#     -Enter 2 if you would like an update on AI jobs/salaries.
#     -Enter 3 if you would like the link to a current AI news story.

#     If the user enters 1, ask them to describe their latest AI project or idea.
#     Ask them to elaborate on their current AI project.
#     If they do not have a current AI project, provide them an idea on a new AI project to start. Assume they are a beginner.

#     If the user enters 2, provide them the top 5 AI job titles based on location and salary.
#     Assume they live in the state of Michigan.

#     If the user enters option 3, provide a link to a news article with "AI" in the title.
#     Use Fox News, CNBC, MSNBC, Wall Street Journal, or similar outlets as sources.
# """

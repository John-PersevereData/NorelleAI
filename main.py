import os
import openai
from dotenv import load_dotenv

load_dotenv()  # Load environment variables from .env file


def get_openai_response(prompt: str) -> str:
    """
    Sends a prompt to the OpenAI API and returns the model's response.

    This function uses the Chat Completions endpoint, which is the modern
    and recommended way to interact with models like gpt-3.5-turbo and gpt-4.

    Args:
        prompt: The user's prompt to send to the model.

    Returns:
        The content of the assistant's response as a string.
    """
    try:
        # It's a best practice to load the API key from an environment variable.
        # Make sure you have OPENAI_API_KEY set in your environment.
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise ValueError("OPENAI_API_KEY environment variable not set.")

        client = openai.OpenAI(api_key=api_key)

        # Create the chat completion request
        response = client.chat.completions.create(
            model="gpt-3.5-turbo",  # You can swap this with "gpt-4" if you have access
            messages=[
                {"role": "system", "content": "You are a helpful assistant."},
                {"role": "user", "content": prompt},
            ],
        )

        # Extract the message content from the response
        return response.choices[0].message.content.strip()

    except openai.APIError as e:
        return f"OpenAI API returned an API Error: {e}"
    except ValueError as e:
        return str(e)
    except Exception as e:
        return f"An unexpected error occurred: {e}"


if __name__ == "__main__":
    # Get prompt from user input
    user_prompt = input("Enter your prompt for OpenAI: ")

    if user_prompt:
        print("\nThinking...")
        response_text = get_openai_response(user_prompt)
        print("\n--- OpenAI Response ---")
        print(response_text)
        print("-----------------------\n")
    else:
        print("No prompt entered. Exiting.")

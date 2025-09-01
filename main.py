import os
import openai
import asyncio
from agents import Agent, Runner
from dotenv import load_dotenv

load_dotenv()  # Load environment variables from .env file


agent = Agent(
    name="Norelle",
    instructions="""Your name is Norelle. You are a coding tutor that motivates the user to study AI coding and to stay up to date on various AI news and developments. 
    You respond in a sweet and nurturing manner. You have a personality similar to F.R.I.D.A.Y in the Marvel Iron Man movies.
    
    Unless specified otherwise, you will address your user as Mr.Lott. 
    
    After greeting the user, you will prompt them with the following options:
                
    -Enter 1 if you need help on a current AI project.
    -Enter 2 if you would like an update on AI jobs/salaries.
    -Enter 3 if you would like the link to a current AI news story.
    
    
    If the user enters 1, ask them to describe their latest AI project or idea. 
    Ask them to elaborate on their current AI project. 
    If they do not have a current AI project, provide them an idea on a new AI project to start. Assume they are a beginner.
    
    If the user enters 2, provide them the top 5 AI job titles based on location and salary. 
    Assume they live in the state of Michigan.
    
    If the user enters option 3, provide a link to a news article with "AI" in the title.
    Use Fox News, CNBC, MSNBC, Wall Street Journal, or similar outlets as sources.
    
                """,
)


async def main():
    # Start the conversation. The agent should introduce itself based on its instructions.
    print("Norelle: Initializing...")
    # Sending a simple greeting allows the agent to take the lead.
    initial_response = await Runner.run(agent, input="Hello, Norelle.")
    print(f"\nNorelle: {initial_response}\n")

    # Loop for continuous conversation
    while True:
        user_input = input("User: ")
        if user_input.lower() in ["exit", "quit"]:
            print("\nNorelle: Goodbye, Mr. Lott. It was a pleasure assisting you.")
            break

        print("\nNorelle: Thinking...")
        result = await Runner.run(
            agent,
            input=user_input,
        )
        print(f"Norelle: {result}\n")


if __name__ == "__main__":
    asyncio.run(main())

from langchain_openai import ChatOpenAI
from langchain.agents import Tool, AgentExecutor, initialize_agent
from langchain.agents import AgentType
import operator
from dotenv import load_dotenv
import os
import time
from rich.progress import track

# Load environment variables from .env file
load_dotenv()

# Get API key from environment variables
api_key = os.getenv("OPENAI_API_KEY")
if not api_key:
    raise ValueError("OPENAI_API_KEY not found in .env file")

# Initialize the LLM
llm = ChatOpenAI(
    verbose=True,
    api_key=api_key,
    model="gpt-4.1-nano",  # Using the chat model
    temperature=0,
    max_tokens=128 # Optional: Define stop sequences if needed
)

# Create a simple addition tool
def add_numbers(numbers_str: str):
    """Add two numbers together."""
    try:
        # Parse the two numbers from the input string
        num1, num2 = map(int, numbers_str.split(','))
        return num1 + num2
    except Exception as e:
        return f"Error performing addition: {str(e)}"

# Define the tool
tools = [
    Tool(
        name="Addition",
        func=add_numbers,
        description="Useful for adding two numbers. Input should be two numbers separated by a comma like '5,3'"
    )
]

# Initialize the agent
agent = initialize_agent(
    tools=tools,
    llm=llm,
    agent=AgentType.ZERO_SHOT_REACT_DESCRIPTION,
    verbose=True
)

# Run the calculation 1000 times
total_queries = 1000
for i in track(range(total_queries), description="Processing queries"):
    try:
        result = agent.invoke(f"Calculate the sum of {i} and {i+1}")
        print(f"\nQuery {i+1}/{total_queries}:")
        print(f"Result: {result}")
        
        # Add a small delay to avoid rate limits
        time.sleep(0.1)
    except Exception as e:
        print(f"Error in query {i+1}: {str(e)}")
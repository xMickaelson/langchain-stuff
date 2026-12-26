from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import HumanMessage
from langchain.tools import tool
# from tavily import TavilyClient
from langchain_tavily import TavilySearch

import os

load_dotenv()

# tavily = TavilyClient()

# @tool
# def search(query : str) -> str:
#     """
#     Tool: that searches over the internet
#     Args: 
#         query: The query to be searched for
#     Returns:
#         The search result
#     """

#     print(f"Search for {query}")
#     return tavily.search(query=query)

llm = ChatGoogleGenerativeAI(
        model="gemini-3.5-flash-lite",
        temperature=0
    )

# tools = [search]
tools = [TavilySearch()]
agent = create_agent(model=llm, tools=tools)

def main():
    print("Hello from langchain-course!")
    result = agent.invoke({
        "messages": HumanMessage(
            content="Search for 3 job posting for an ai engineer using langchain in bangalore and list there details"
        )
    })
    print(result)


if __name__ == "__main__":
    main()

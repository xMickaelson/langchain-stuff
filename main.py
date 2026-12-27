from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import HumanMessage
from langchain.tools import tool
from typing import List
# from tavily import TavilyClient
from langchain_tavily import TavilySearch

import os

from langsmith import BaseModel
from pydantic import Field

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

class Sources(BaseModel):
    """Schema for a source used by the Agent"""
    url:str = Field(description="The URL of the source")


class AgentResponse(BaseModel):
    """Schema for agent response with answer and sources"""
    answer:str = Field(description="The agent's answer to the query")
    sources:List[Sources] = Field(default_factory=list, description="List of sources used to generate the answer")

# tools = [search]
tools = [TavilySearch()]
agent = create_agent(model=llm, tools=tools, response_format=AgentResponse)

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

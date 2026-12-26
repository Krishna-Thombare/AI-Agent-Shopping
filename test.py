from langchain_groq import ChatGroq
from shopping_agent import search_products

llm = ChatGroq(
    model="openai/gpt-oss-120b",
    temperature=0
)

response = llm.bind_tools([search_products]).invoke(
    "Find organic honey under $20"
)

print(response)
print(response.tool_calls)
from langchain_core.messages import SystemMessage
from langchain_openai import ChatOpenAI
from langchain_ollama import ChatOllama

from langgraph.graph import START, StateGraph, MessagesState
from langgraph.prebuilt import tools_condition, ToolNode

import os, getpass


def _set_env(var: str):
    if not os.environ.get(var):
        os.environ[var] = getpass.getpass(f"{var}: ")


if os.environ.get("LANGSMITH_GATEWAY", "").lower() not in (
    "",
    "false",
    "0",
    "no",
) and not os.environ.get("OPENAI_API_BASE"):
    if not os.environ.get("LANGSMITH_GATEWAY_API_KEY"):
        _set_env("LANGSMITH_API_KEY")
# else:
# _set_env("OPENAI_API_KEY")
else:
    _set_env("GROQ_API_KEY")


def subber(a: int, b: int) -> int:
    """subtract  b from a

    Args:
        a: first int
        b: second int
    """
    return a - b


def summer(a: int, b: int) -> int:
    """summer a and b.

    Args:
        a: first int
        b: second int
    """
    return a + b


def add(a: int, b: int) -> int:
    """Adds a and b.

    Args:
        a: first int
        b: second int
    """
    return a + b


def multiply(a: int | float, b: int | float) -> int:
    """Multiplies a and b.

    Args:
        a: first int
        b: second int
    """
    return a * b


def divide(a: int, b: int) -> float:
    """Divide a and b.

    Args:
        a: first int
        b: second int
    """
    return a / b


tools = [
    add,
    multiply,
    divide,
    summer,
    subber,
]

# Define LLM with bound tools
# llm = ChatOpenAI(model="gpt-4o")
llm = ChatOllama(model="qwen3.5:4b")
llm_with_tools = llm.bind_tools(tools)

# System message
sys_msg = SystemMessage(
    content="You are a helpful assistant tasked with writing performing arithmetic on a set of inputs."
)


# Node
# def assistant(state: MessagesState):
#     return {
#         "messages": [
#             llm_with_tools.invoke(
#                 # [sys_msg] +
#                 state["messages"]
#             )
#         ]
#     }


def assistant(state: MessagesState):
    return {"messages": [llm_with_tools.invoke(state["messages"])]}


# Build graph
builder = StateGraph(MessagesState)
builder.add_node("assistant", assistant)
builder.add_node("tools", ToolNode(tools))
builder.add_edge(START, "assistant")
builder.add_conditional_edges(
    "assistant",
    # If the latest message (result) from assistant is a tool call -> tools_condition routes to tools
    # If the latest message (result) from assistant is a not a tool call -> tools_condition routes to END
    tools_condition,
)
builder.add_edge("tools", "assistant")

# Compile graph
graph = builder.compile()

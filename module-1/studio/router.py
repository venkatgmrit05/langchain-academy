from langchain_openai import ChatOpenAI
from langchain_ollama import ChatOllama
from langgraph.graph import MessagesState
from langgraph.graph import StateGraph, START, END
from langgraph.prebuilt import ToolNode, tools_condition

# Tool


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


def divide(a: int, b: int) -> int:
    """divide a by b.

    Args:
        a: first int
        b: second int
    """
    return a / b


def multiply(a: int, b: int) -> int:
    """Multiplies a and b.

    Args:
        a: first int
        b: second int
    """
    return a * b


# LLM with bound tool
# llm = ChatOpenAI(model="gpt-4o")
llm = ChatOllama(model="qwen3.5:4b")
llm_with_tools = llm.bind_tools([multiply, divide, summer, subber])


# Node
def tool_calling_llm(state: MessagesState):
    return {"messages": [llm_with_tools.invoke(state["messages"])]}


# Build graph
builder = StateGraph(MessagesState)
builder.add_node("tool_calling_llm", tool_calling_llm)
builder.add_node("tools", ToolNode([multiply, divide, summer, subber]))
builder.add_edge(START, "tool_calling_llm")
builder.add_conditional_edges(
    "tool_calling_llm",
    # If the latest message (result) from assistant is a tool call -> tools_condition routes to tools
    # If the latest message (result) from assistant is a not a tool call -> tools_condition routes to END
    tools_condition,
)
builder.add_edge("tools", END)

# Compile graph
graph = builder.compile()

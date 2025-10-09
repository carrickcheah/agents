from typing import Literal, TypedDict
from typing_extensions import Annotated

from dotenv import load_dotenv
from langchain_core.messages import BaseMessage, HumanMessage
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.types import Command

# Import agents from my_agents module
from my_agents import (
    classification_agent,
    return_agent,
    retention_agent,
    information_agent,
)

# Load environment variables from .env file
load_dotenv()


# ============================================================================
# STATE SCHEMA
# ============================================================================
class WorkflowState(TypedDict):
    """State schema for the customer service workflow."""

    messages: Annotated[list[BaseMessage], add_messages]
    classification: str | None
    user_approved: bool | None
    final_message: str | None


# ============================================================================
# WORKFLOW NODES
# ============================================================================


def classification_node(state: WorkflowState) -> Command[Literal["return_node", "retention_node", "information_node"]]:
    """Classify user intent and route to appropriate agent."""
    result = classification_agent.invoke({"messages": state["messages"]})

    classification = result["structured_response"].classification

    # Route based on classification
    if classification == "return_item":
        goto_node = "return_node"
    elif classification == "cancel_subscription":
        goto_node = "retention_node"
    else:  # get_information or unknown
        goto_node = "information_node"

    return Command(
        update={
            "messages": result["messages"],
            "classification": classification,
        },
        goto=goto_node,
    )


def return_node(state: WorkflowState) -> Command[Literal["user_approval"]]:
    """Handle return requests."""
    result = return_agent.invoke({"messages": state["messages"]})

    return Command(
        update={"messages": result["messages"]},
        goto="user_approval",
    )


def retention_node(state: WorkflowState) -> Command[Literal[END]]:
    """Handle retention/cancellation requests."""
    result = retention_agent.invoke({"messages": state["messages"]})

    return Command(
        update={
            "messages": result["messages"],
            "final_message": result["messages"][-1].content,
        },
        goto=END,
    )


def information_node(state: WorkflowState) -> Command[Literal[END]]:
    """Handle information requests."""
    result = information_agent.invoke({"messages": state["messages"]})

    return Command(
        update={
            "messages": result["messages"],
            "final_message": result["messages"][-1].content,
        },
        goto=END,
    )


def user_approval_node(state: WorkflowState) -> Command[Literal["approved_end", "rejected_end"]]:
    """Request user approval for the proposed solution."""
    # TODO: Implement actual human approval mechanism
    # For now, simulate approval request
    print("\n" + "=" * 60)
    print("USER APPROVAL REQUIRED")
    print("=" * 60)
    print(f"Agent says: {state['messages'][-1].content}")
    print("\nDoes this work for you? (yes/no): ", end="")

    # Simulated approval (in production, this would be async/human-in-the-loop)
    approval = True  # TODO: Replace with actual input or async approval mechanism

    # Route based on approval
    goto_node = "approved_end" if approval else "rejected_end"

    return Command(
        update={"user_approved": approval},
        goto=goto_node,
    )


def approved_end_node(state: WorkflowState) -> Command[Literal[END]]:
    """Handle approved return."""
    return Command(
        update={"final_message": "Your return is on the way."},
        goto=END,
    )


def rejected_end_node(state: WorkflowState) -> Command[Literal[END]]:
    """Handle rejected return."""
    return Command(
        update={"final_message": "What else can I help you with?"},
        goto=END,
    )


# ============================================================================
# WORKFLOW GRAPH CONSTRUCTION
# ============================================================================


def build_workflow() -> StateGraph:
    """Build the customer service workflow graph."""
    # Create graph
    workflow = StateGraph(WorkflowState)

    # Add nodes
    workflow.add_node("classification_node", classification_node)
    workflow.add_node("return_node", return_node)
    workflow.add_node("retention_node", retention_node)
    workflow.add_node("information_node", information_node)
    workflow.add_node("user_approval", user_approval_node)
    workflow.add_node("approved_end", approved_end_node)
    workflow.add_node("rejected_end", rejected_end_node)

    # Add edges
    workflow.add_edge(START, "classification_node")
    # Note: Routing from classification_node and user_approval is handled by Command in the nodes

    return workflow


# Export compiled graph for LangGraph Studio/dev server
# Note: LangGraph dev server handles persistence automatically, so no checkpointer needed
graph = build_workflow().compile()


# ============================================================================
# MAIN EXECUTION
# ============================================================================


def run_workflow(user_input: str) -> dict:
    """Run the customer service workflow.

    Args:
        user_input: User's initial message

    Returns:
        Final state dictionary containing conversation and results
    """
    # Build and compile workflow
    workflow = build_workflow()
    checkpointer = MemorySaver()
    app = workflow.compile(checkpointer=checkpointer)

    # Initial state
    initial_state = {
        "messages": [HumanMessage(content=user_input)],
        "classification": None,
        "user_approved": None,
        "final_message": None,
    }

    # Run workflow
    config = {"configurable": {"thread_id": "customer_service_001"}}
    final_state = app.invoke(initial_state, config=config)

    return final_state


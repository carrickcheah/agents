from typing import Literal, TypedDict
from typing_extensions import Annotated

from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain.chat_models import init_chat_model
from langchain_core.messages import BaseMessage, HumanMessage
from langchain_core.tools import tool
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.types import Command
from pydantic import BaseModel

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
# TOOLS
# ============================================================================
@tool
def get_retention_offers(
    customer_id: str,
    account_type: str,
    current_plan: str,
    tenure_months: int,
    recent_complaints: bool,
) -> str:
    """Get retention offers for a customer based on their profile.

    Args:
        customer_id: Customer ID
        account_type: Type of account (residential/business)
        current_plan: Current service plan
        tenure_months: How long customer has been with company
        recent_complaints: Whether customer has recent complaints
    """
    # TODO: Implement actual retention offer logic
    return "20% discount available for 1 year on current plan"


# ============================================================================
# RESPONSE SCHEMAS
# ============================================================================
class ClassificationSchema(BaseModel):
    """Schema for classification agent output."""

    classification: Literal["return_item", "cancel_subscription", "get_information"]


# ============================================================================
# AGENT DEFINITIONS
# ============================================================================

# Initialize base model
llm = init_chat_model(
    "anthropic:claude-3-5-haiku-latest",
    temperature=1,
    max_retries=3,
    max_tokens=2048,
    top_p=1,
)

# Classification Agent
classification_agent = create_agent(
    model=llm,
    system_prompt="""Classify the user's intent into one of the following categories: "return_item", "cancel_subscription", or "get_information".

1. Any device-related return requests should route to return_item.
2. Any retention or cancellation risk, including any request for discounts should route to cancel_subscription.
3. Any other requests should go to get_information.""",
    response_format=ClassificationSchema,
)

# Return Agent
return_agent = create_agent(
    model=llm,
    system_prompt="Offer a replacement device with free shipping.",
)

# Retention Agent
retention_agent = create_agent(
    model=llm,
    tools=[get_retention_offers],
    system_prompt="You are a customer retention conversational agent whose goal is to prevent subscription cancellations. Ask for their current plan and reason for dissatisfaction. Use the get_retention_offers to identify return options. For now, just say there is a 20% offer available for 1 year.",
)

# Information Agent
POLICY_INFO = """You are an information agent for answering informational queries. Your aim is to provide clear, concise responses to user questions. Use the policy below to assemble your answer.

Company Name: HorizonTel Communications Industry: Telecommunications Region: North America
📋 Policy Summary: Mobile Service Plan Adjustments
Policy ID: MOB-PLN-2025-03 Effective Date: March 1, 2025 Applies To: All residential and small business mobile customers
Purpose: To ensure customers have transparent and flexible options when modifying or upgrading their existing mobile service plans.
🔄 Plan Changes & Upgrades
Eligibility: Customers must have an active account in good standing (no outstanding balance > $50).
Upgrade Rules:
Device upgrades are permitted once every 12 months if the customer is on an eligible plan.
Early upgrades incur a $99 early-change fee unless the new plan's monthly cost is higher by at least $15.
Downgrades: Customers can switch to a lower-tier plan at any time; changes take effect at the next billing cycle.
CS Rep Tip: When customers request plan changes, confirm their next billing cycle and remind them that prorated charges may apply. Always check for active device installment agreements before confirming a downgrade.
💰 Billing & Credits
Billing Cycle: Monthly, aligned with the activation date.
Credit Adjustments:
Overcharges under $10 are automatically credited to the next bill.
For amounts >$10, open a "Billing Adjustment – Tier 2" ticket for supervisor review.
Refund Policy:
Refunds are issued to the original payment method within 7–10 business days.
For prepaid accounts, credits are applied to the balance—no cash refunds.
CS Rep Tip: If a customer reports a billing discrepancy within 30 days, you can issue an immediate one-time goodwill credit (up to $25) without manager approval.
🛜 Network & Outage Handling
Planned Maintenance: Customers receive SMS alerts for outages >1 hour.
Unplanned Outages:
Check the internal "Network Status Dashboard" before escalating.
If multiple customers in a region report the same issue, tag the ticket as "Regional Event – Network Ops."
Compensation: Customers experiencing service interruption exceeding 24 consecutive hours are eligible for a 1-day service credit upon request.
📞 Retention & Cancellations
Notice Period: 30 days for postpaid accounts; immediate for prepaid.
Retention Offers:
Agents may offer up to 20% off the next 3 billing cycles if the customer cites "cost concerns."
Retention codes must be logged under "RET-SAVE20."
Cancellation Fee:
Applies only to term contracts (usually $199 flat rate).
Fee waived for verified relocation to non-serviceable area.
CS Rep Tip: Before processing a cancellation, review alternative retention offers—customers frequently stay when offered a temporary discount or bonus data package."""

information_agent = create_agent(
    model=llm,
    system_prompt=POLICY_INFO,
)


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


if __name__ == "__main__":
    print("Customer Service Workflow - LangChain v1 + LangGraph\n")

    # Test cases
    test_cases = [
        "I want to return my phone, it's not working properly",
        "I'm thinking about canceling my subscription, it's too expensive",
        "What is your refund policy for billing errors?",
    ]

    for i, test_input in enumerate(test_cases, 1):
        print(f"\n{'=' * 80}")
        print(f"TEST CASE {i}")
        print(f"{'=' * 80}")
        print(f"User: {test_input}\n")

        result = run_workflow(test_input)

        print(f"\nClassification: {result['classification']}")
        print(f"Final Message: {result['final_message']}")
        print(f"\nFull conversation:")
        for msg in result["messages"]:
            role = msg.__class__.__name__
            content = msg.content[:100] + "..." if len(msg.content) > 100 else msg.content
            print(f"  [{role}] {content}")

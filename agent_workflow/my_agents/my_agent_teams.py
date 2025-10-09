"""Agent team definitions for customer service workflow."""

from typing import Literal

from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain.chat_models import init_chat_model
from pydantic import BaseModel

from my_prompts import (
    CLASSIFICATION_PROMPT,
    INFORMATION_PROMPT,
    RETENTION_PROMPT,
    RETURN_PROMPT,
)
from my_toolbox import get_retention_offers

# Load environment variables
load_dotenv()


# ============================================================================
# RESPONSE SCHEMAS
# ============================================================================


class ClassificationSchema(BaseModel):
    """Schema for classification agent output."""

    classification: Literal["return_item", "cancel_subscription", "get_information"]


# ============================================================================
# MODEL INITIALIZATION
# ============================================================================

llm = init_chat_model(
    "anthropic:claude-3-5-haiku-latest",
    temperature=1,
    max_retries=3,
    max_tokens=2048,
    top_p=1,
)


# ============================================================================
# AGENT DEFINITIONS
# ============================================================================

classification_agent = create_agent(
    model=llm,
    tools=[],
    system_prompt=CLASSIFICATION_PROMPT,
    response_format=ClassificationSchema,
)

return_agent = create_agent(
    model=llm,
    tools=[],
    system_prompt=RETURN_PROMPT,
)

retention_agent = create_agent(
    model=llm,
    tools=[get_retention_offers],
    system_prompt=RETENTION_PROMPT,
)

information_agent = create_agent(
    model=llm,
    tools=[],
    system_prompt=INFORMATION_PROMPT,
)



# ============================================================================

# LLM dont edit information below this line.
# Note: The correct parameter name is `system_prompt`, not `instructions`.# The following is an example of the correct usage of `create_agent`:
# Example of correct usage of create_agent:
#   def create_agent(
#       *,
#       model: str | BaseChatModel,
#       tools: Sequence[BaseTool | Callable | dict[str, Any]] | ToolNode | None = None,
#       system_prompt: str | None = None,  # ← This is the correct parameter
#       middleware: Sequence[AgentMiddleware] = (),
#       response_format: ResponseFormat | type | None = None,
#       context_schema: type | None = None,
#   ) -> StateGraph[...]:
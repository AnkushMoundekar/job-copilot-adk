"""Shared ADK Runner helper for executing structured-output LlmAgents."""

from typing import TypeVar
import uuid

from google.adk.agents import LlmAgent
from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService
from google.genai import types
from pydantic import BaseModel

T = TypeVar("T", bound=BaseModel)


async def run_structured_agent(
    agent: LlmAgent,
    prompt: str,
    schema: type[T],
    app_name: str,
) -> T:
    """Execute a single-turn LlmAgent and validate its final JSON response."""
    session_service = InMemorySessionService()
    user_id = "pipeline_user"
    session_id = str(uuid.uuid4())
    await session_service.create_session(
        app_name=app_name,
        user_id=user_id,
        session_id=session_id,
    )

    runner = Runner(
        agent=agent,
        app_name=app_name,
        session_service=session_service,
    )
    user_message = types.Content(
        role="user",
        parts=[types.Part.from_text(text=prompt)],
    )

    final_text = ""
    async for event in runner.run_async(
        user_id=user_id,
        session_id=session_id,
        new_message=user_message,
    ):
        if event.is_final_response() and event.content and event.content.parts:
            part_texts = [part.text for part in event.content.parts if part.text]
            if part_texts:
                final_text = "\n".join(part_texts).strip()

    if not final_text:
        raise RuntimeError(
            f"Agent '{agent.name}' completed without returning structured output."
        )

    return schema.model_validate_json(final_text)

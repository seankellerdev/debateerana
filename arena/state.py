from __future__ import annotations

import operator
from dataclasses import dataclass
from typing import Annotated, Dict, Literal, Optional

from langchain_core.messages import BaseMessage
from typing_extensions import TypedDict

from .tools import ToolEvent


@dataclass
class TurnScore:
    """Represents the score awarded to an agent for a single turn in the debate.
    
    Attributes:
        agent: Identifier of the agent who received the score
        awarded: Numeric score awarded
        reasons: Explanation of how the score was calculated
    """
    agent: str
    awarded: float
    reasons: str


class DebateState(TypedDict):
    """Typed dictionary representing the complete state of a debate.
    
    This class defines the structure of the state that is passed between
    different nodes in the debate graph. It tracks all relevant information
    about the debate's progress, participants, and outcomes.
    
    Attributes:
        messages: List of all messages exchanged in the debate
        tool_log: History of all tool usage events
        topic: The current debate topic
        current_speaker: Agent who is currently speaking ("elena" or "marcus")
        last_speaker: Agent who spoke in the previous turn
        pending_interrupt: Agent who has been interrupted, if any
        moderator_prompt: Most recent input from the moderator
        turn_count: Current turn number
        max_turns: Maximum number of turns in the debate
        scores: Dictionary mapping agent names to their current scores
        last_score: Score awarded in the most recent turn
        exit_requested: Whether the debate should end
        last_tool_event: Most recent tool usage event
        recent_tools: List of tools used in the current turn
        tool_context: Context from tools to be used in the next response
        final_summary: Summary of the debate when it concludes
    """
    messages: Annotated[list[BaseMessage], operator.add]
    tool_log: Annotated[list[ToolEvent], operator.add]
    topic: str
    current_speaker: Literal["elena", "marcus"]
    last_speaker: Optional[Literal["elena", "marcus"]]
    pending_interrupt: Optional[Literal["elena", "marcus"]]
    moderator_prompt: Optional[str]
    turn_count: int
    max_turns: int
    scores: Dict[str, float]
    last_score: Optional[TurnScore]
    exit_requested: bool
    last_tool_event: Optional[ToolEvent]
    recent_tools: Optional[list[ToolEvent]]
    tool_context: Optional[str]
    final_summary: Optional[str]

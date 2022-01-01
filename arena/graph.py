from __future__ import annotations

from typing import Dict

from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langgraph.graph import END, StateGraph

from .agents import get_agents_with_tools
from .config import AgentProfile, load_llm
from .scoring import apply_turn_score, compute_turn_score
from .state import DebateState


def moderator_node(state: DebateState) -> Dict[str, object]:
    """Process moderator input and determine the next action in the debate.
    
    Handles special commands like 'exit' and routes messages to the appropriate agent.
    
    Args:
        state: Current state of the debate
        
    Returns:
        Dictionary containing updates to the debate state based on moderator input
    """
    prompt = (state.get("moderator_prompt") or "").strip()
    if not prompt:
        return {}
    lower = prompt.lower()
    if lower in {"exit", "quit"}:
        return {"exit_requested": True, "moderator_prompt": None}
    target = state["current_speaker"]
    # Choose the first named agent in the moderator prompt, if any.
    positions = {name: lower.find(name) for name in ["elena", "marcus"] if lower.find(name) != -1}
    if positions:
        target = min(positions, key=positions.get)
    return {
        "messages": [HumanMessage(content=prompt)],
        "pending_interrupt": target,
        "moderator_prompt": None,
    }


def route_next(state: DebateState):
    """Determine the next node to execute in the debate flow.
    
    Args:
        state: Current state of the debate
        
    Returns:
        str: Name of the next node to execute, or END to terminate
    """
    if state.get("exit_requested"):
        return END
    if state.get("pending_interrupt"):
        return state["pending_interrupt"]
    if state["turn_count"] >= state["max_turns"]:
        return "summary"
    return state["current_speaker"]


def score_node(state: DebateState, profiles: Dict[str, AgentProfile]) -> Dict[str, object]:
    """Calculate and update scores for the last speaker's turn.
    
    Args:
        state: Current state of the debate
        profiles: Dictionary of agent profiles
        
    Returns:
        Dictionary containing updated scores and the last score awarded
    """
    speaker = state.get("last_speaker")
    if not speaker:
        return {}
    profile = profiles[speaker]
    ai_message = next((m for m in reversed(state["messages"]) if isinstance(m, AIMessage)), None)
    tools_used = state.get("recent_tools") or []
    if ai_message is None:
        return {}
    turn_score = compute_turn_score(state, profile, ai_message, tools_used)
    updated = apply_turn_score(state, turn_score)
    return {"scores": updated["scores"], "last_score": turn_score}


def summary_node(profiles: Dict[str, AgentProfile]):
    """Generate a summary of the debate and final scores.
    
    Args:
        profiles: Dictionary of agent profiles
        
    Returns:
        A function that generates the summary when called with the debate state
    """
    def node(state: DebateState) -> Dict[str, object]:
        """Generate and return the debate summary with final scores.
        
        Args:
            state: Current state of the debate
            
        Returns:
            Dictionary containing the final summary and exit flag
        """
        llm = load_llm()
        prompt = ChatPromptTemplate.from_messages(
            [
                ("system", "Provide a concise, neutral summary of the debate with 3 bullets."),
                MessagesPlaceholder("messages"),
            ]
        )
        chain = prompt | llm
        summary_msg = chain.invoke({"messages": state["messages"], "topic": state["topic"]})
        summary_text = summary_msg.content if isinstance(summary_msg, AIMessage) else str(summary_msg)

        score_lines = []
        scores = state.get("scores", {})
        for key, profile in profiles.items():
            score_lines.append(f"- {profile.name}: {scores.get(key, 0.0):.2f}")
        leader_key = max(scores, key=scores.get) if scores else None
        if scores:
            max_score = scores[leader_key]
            leaders = [profiles[k].name for k, v in scores.items() if v == max_score]
            leader_name = ", ".join(leaders)
        else:
            leader_name = "N/A"
        scoreboard_block = "\n".join(["Final Scoreboard:", ""] + score_lines + [f"", f"Leading Agent: {leader_name}"])

        if summary_text.count("-") < 2:
            # Fallback: create simple bullets if model did not return a bullet list.
            last_ai = next((m.content for m in reversed(state["messages"]) if isinstance(m, AIMessage)), "")
            summary_text = "\n".join(
                [
                    "- Debate topic: " + state.get("topic", "n/a"),
                    "- Key points exchanged: " + (str(last_ai)[:120] or "n/a"),
                    "- Outcome: see scoreboard below.",
                ]
            )

        combined = f"{summary_text}\n\n{scoreboard_block}"
        return {"final_summary": combined, "exit_requested": True}

    return node


def build_app():
    """Construct and configure the debate state machine.
    
    Sets up the graph structure with all nodes and edges that define the debate flow.
    
    Returns:
        Tuple containing the compiled graph and agent profiles
    """
    profiles, agent_nodes, tool_nodes = get_agents_with_tools()
    graph = StateGraph(DebateState)
    graph.add_node("moderator", moderator_node)
    graph.add_node("elena_tools", tool_nodes["elena"])
    graph.add_node("marcus_tools", tool_nodes["marcus"])
    graph.add_node("elena", agent_nodes["elena"])
    graph.add_node("marcus", agent_nodes["marcus"])
    graph.add_node("score", lambda state: score_node(state, profiles))
    graph.add_node("summary", summary_node(profiles))
    graph.set_entry_point("moderator")
    graph.add_conditional_edges(
        "moderator",
        route_next,
        {
            "elena": "elena_tools",
            "marcus": "marcus_tools",
            "summary": "summary",
            END: END,
        },
    )
    graph.add_edge("elena_tools", "elena")
    graph.add_edge("marcus_tools", "marcus")
    graph.add_edge("elena", "score")
    graph.add_edge("marcus", "score")

    def after_score(state: DebateState):
        """Determine the next step after scoring a turn.
        
        Args:
            state: Current state of the debate
            
        Returns:
            str: Next node to execute ('summary' if debate should end, otherwise END)
        """
        if state.get("exit_requested") or state["turn_count"] >= state["max_turns"]:
            return "summary"
        return END

    graph.add_conditional_edges(
        "score",
        after_score,
        {
            "summary": "summary",
            END: END,
        },
    )
    graph.add_edge("summary", END)
    return graph.compile(), profiles

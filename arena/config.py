from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Dict, List, Optional

from langchain_anthropic import ChatAnthropic
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_openai import ChatOpenAI
from langchain_core.tools import BaseTool

from .tools import default_tools


@dataclass
class AgentProfile:
    """Configuration class representing an agent's profile and capabilities.
    
    Attributes:
        key: Unique identifier for the agent
        name: Display name of the agent
        persona: Brief description of the agent's character and focus
        style: Description of the agent's communication style
        color: Color code for console output
        tools: List of tools available to the agent
    """
    key: str
    name: str
    persona: str
    style: str
    color: str
    tools: List[BaseTool]


def build_profiles() -> Dict[str, AgentProfile]:
    """Create and configure the default agent profiles for the debate.
    
    Returns:
        Dictionary mapping agent keys to their respective AgentProfile instances
    """
    tools = default_tools()
    return {
        "elena": AgentProfile(
            key="elena",
            name="Elena Romano",
            persona="Academic researcher focused on evidence and precedent.",
            style="Synthesizes studies, cites findings, and is precise with definitions.",
            color="cyan",
            tools=tools,
        ),
        "marcus": AgentProfile(
            key="marcus",
            name="Marcus Chen",
            persona="Pragmatic systems thinker centered on implementation trade-offs.",
            style="Grounded in operational details, stress-tests proposals, highlights risk.",
            color="magenta",
            tools=tools,
        ),
    }


class OfflineEchoLLM(BaseChatModel):
    """Fallback chat model that echoes back inputs when no API keys are available.
    
    This is used as a fallback when neither OpenAI nor Anthropic API keys are provided,
    allowing the application to run in a limited offline mode.
    
    Attributes:
        model_name: Name identifier for the model
        persona: Optional persona description for the fallback responses
    """

    model_name: str = "offline-echo"
    persona: Optional[str] = None

    @property
    def _llm_type(self) -> str:
        """Return the type of the language model.
        
        Returns:
            String identifier for the model type
        """
        return "offline-echo"

    def _generate(self, messages, stop=None, run_manager=None) -> ChatResult:
        """Generate a response by echoing back the last non-system message.
        
        Args:
            messages: List of message objects from the conversation
            stop: Optional list of stop sequences
            run_manager: Optional callback manager for the generation process
            
        Returns:
            ChatResult containing the generated response
        """
        last_non_system = next((m for m in reversed(messages) if getattr(m, "type", "") != "system"), None)
        last_content = getattr(last_non_system, "content", "")
        content = f"(offline mode) {self.persona or 'debater'} responding to: {last_content}"
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content=content))])


def load_llm() -> BaseChatModel:
    """Load and configure the appropriate language model based on environment variables.
    
    The model provider and settings can be configured using environment variables:
    - MODEL_PROVIDER: Either 'openai' (default) or 'anthropic'
    - MODEL_NAME: Name of the model to use (default: 'gpt-4o-mini')
    - MODEL_TEMPERATURE: Temperature setting for generation (default: 0.4)
    - OPENAI_API_KEY: API key for OpenAI models
    - ANTHROPIC_API_KEY: API key for Anthropic models
    
    Returns:
        Configured instance of a language model, or OfflineEchoLLM if no API keys are found
    """
    provider = os.getenv("MODEL_PROVIDER", "openai").lower()
    model_name = os.getenv("MODEL_NAME", "gpt-4o-mini")
    temperature = float(os.getenv("MODEL_TEMPERATURE", "0.4"))
    openai_key = os.getenv("OPENAI_API_KEY")
    anthropic_key = os.getenv("ANTHROPIC_API_KEY")
    if provider == "anthropic" and anthropic_key:
        return ChatAnthropic(model=model_name, temperature=temperature, streaming=True)
    if provider == "openai" and openai_key:
        return ChatOpenAI(model=model_name, temperature=temperature, streaming=True)
    return OfflineEchoLLM(persona="fallback debater")

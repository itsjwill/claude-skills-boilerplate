"""
LLM Client for Claude Skills Toolkit

A production-ready client for interacting with various LLM providers,
with primary focus on Anthropic's Claude models.
"""

import asyncio
import json
import logging
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass
from enum import Enum
from typing import Any, AsyncIterator, Dict, List, Optional, Union

import httpx
from anthropic import Anthropic, AsyncAnthropic
from anthropic.types import Message, MessageParam

# Configure logging
logger = logging.getLogger(__name__)


class ModelProvider(Enum):
    """Supported LLM providers."""
    ANTHROPIC = "anthropic"
    OPENAI = "openai"  # Future support
    LOCAL = "local"    # Future support


class MessageRole(Enum):
    """Message roles in conversation."""
    USER = "user"
    ASSISTANT = "assistant"
    SYSTEM = "system"


@dataclass
class LLMMessage:
    """Standardized message format across providers."""
    role: MessageRole
    content: str
    metadata: Optional[Dict[str, Any]] = None
    
    def to_anthropic_format(self) -> MessageParam:
        """Convert to Anthropic message format."""
        return {
            "role": self.role.value if self.role != MessageRole.SYSTEM else "user",
            "content": self.content
        }


@dataclass
class LLMResponse:
    """Standardized response format."""
    content: str
    model: str
    usage: Optional[Dict[str, int]] = None
    metadata: Optional[Dict[str, Any]] = None
    response_time: Optional[float] = None


@dataclass
class LLMConfig:
    """Configuration for LLM client."""
    provider: ModelProvider
    model: str
    api_key: Optional[str] = None
    base_url: Optional[str] = None
    max_tokens: int = 4096
    temperature: float = 0.7
    timeout: int = 60
    max_retries: int = 3
    retry_delay: float = 1.0


class LLMError(Exception):
    """Base exception for LLM operations."""
    pass


class RateLimitError(LLMError):
    """Raised when rate limit is exceeded."""
    pass


class InvalidModelError(LLMError):
    """Raised when model is not supported."""
    pass


class BaseLLMClient(ABC):
    """Abstract base class for LLM clients."""
    
    def __init__(self, config: LLMConfig):
        self.config = config
        self._setup_client()
    
    @abstractmethod
    def _setup_client(self) -> None:
        """Setup the underlying client."""
        pass
    
    @abstractmethod
    async def generate(
        self,
        messages: List[LLMMessage],
        **kwargs
    ) -> LLMResponse:
        """Generate a response from messages."""
        pass
    
    @abstractmethod
    async def stream(
        self,
        messages: List[LLMMessage],
        **kwargs
    ) -> AsyncIterator[str]:
        """Stream response tokens."""
        pass


class AnthropicClient(BaseLLMClient):
    """Anthropic Claude client implementation."""
    
    SUPPORTED_MODELS = {
        "claude-3-5-sonnet-20241022",
        "claude-3-5-haiku-20241022", 
        "claude-3-opus-20240229",
        "claude-3-sonnet-20240229",
        "claude-3-haiku-20240307"
    }
    
    def _setup_client(self) -> None:
        """Setup Anthropic clients."""
        if not self.config.api_key:
            raise ValueError("API key required for Anthropic client")
        
        if self.config.model not in self.SUPPORTED_MODELS:
            raise InvalidModelError(f"Model {self.config.model} not supported")
        
        self.client = Anthropic(
            api_key=self.config.api_key,
            timeout=self.config.timeout
        )
        self.async_client = AsyncAnthropic(
            api_key=self.config.api_key,
            timeout=self.config.timeout
        )
    
    def _prepare_messages(
        self, 
        messages: List[LLMMessage]
    ) -> tuple[Optional[str], List[MessageParam]]:
        """Prepare messages for Anthropic API."""
        system_message = None
        anthropic_messages = []
        
        for msg in messages:
            if msg.role == MessageRole.SYSTEM:
                system_message = msg.content
            else:
                anthropic_messages.append(msg.to_anthropic_format())
        
        return system_message, anthropic_messages
    
    async def generate(
        self,
        messages: List[LLMMessage],
        **kwargs
    ) -> LLMResponse:
        """Generate response using Anthropic API."""
        start_time = time.time()
        
        try:
            system_message, anthropic_messages = self._prepare_messages(messages)
            
            # Prepare request parameters
            request_params = {
                "model": self.config.model,
                "messages": anthropic_messages,
                "max_tokens": kwargs.get("max_tokens", self.config.max_tokens),
                "temperature": kwargs.get("temperature", self.config.temperature),
            }
            
            if system_message:
                request_params["system"] = system_message
            
            # Make API call with retries
            response = await self._make_request_with_retry(request_params)
            
            response_time = time.time() - start_time
            
            return LLMResponse(
                content=response.content[0].text,
                model=response.model,
                usage={
                    "input_tokens": response.usage.input_tokens,
                    "output_tokens": response.usage.output_tokens
                },
                response_time=response_time
            )
            
        except Exception as e:
            logger.error(f"Error generating response: {e}")
            raise LLMError(f"Failed to generate response: {e}") from e
    
    async def stream(
        self,
        messages: List[LLMMessage],
        **kwargs
    ) -> AsyncIterator[str]:
        """Stream response tokens."""
        try:
            system_message, anthropic_messages = self._prepare_messages(messages)
            
            request_params = {
                "model": self.config.model,
                "messages": anthropic_messages,
                "max_tokens": kwargs.get("max_tokens", self.config.max_tokens),
                "temperature": kwargs.get("temperature", self.config.temperature),
            }
            
            if system_message:
                request_params["system"] = system_message
            
            async with self.async_client.messages.stream(**request_params) as stream:
                async for text in stream.text_stream:
                    yield text
                    
        except Exception as e:
            logger.error(f"Error streaming response: {e}")
            raise LLMError(f"Failed to stream response: {e}") from e
    
    async def _make_request_with_retry(self, request_params: Dict[str, Any]) -> Message:
        """Make API request with exponential backoff retry."""
        last_exception = None
        
        for attempt in range(self.config.max_retries):
            try:
                return await self.async_client.messages.create(**request_params)
                
            except Exception as e:
                last_exception = e
                
                # Check if it's a rate limit error
                if hasattr(e, 'status_code') and e.status_code == 429:
                    if attempt < self.config.max_retries - 1:
                        delay = self.config.retry_delay * (2 ** attempt)
                        logger.warning(f"Rate limited, retrying in {delay}s...")
                        await asyncio.sleep(delay)
                        continue
                    else:
                        raise RateLimitError("Rate limit exceeded") from e
                
                # For other errors, don't retry
                raise
        
        raise last_exception


class LLMClient:
    """Main LLM client that supports multiple providers."""
    
    def __init__(self, config: LLMConfig):
        self.config = config
        self._client = self._create_client()
    
    def _create_client(self) -> BaseLLMClient:
        """Create appropriate client based on provider."""
        if self.config.provider == ModelProvider.ANTHROPIC:
            return AnthropicClient(self.config)
        else:
            raise ValueError(f"Provider {self.config.provider} not supported yet")
    
    async def chat(
        self,
        message: str,
        conversation_history: Optional[List[LLMMessage]] = None,
        system_prompt: Optional[str] = None,
        **kwargs
    ) -> LLMResponse:
        """Simple chat interface."""
        messages = []
        
        # Add system prompt if provided
        if system_prompt:
            messages.append(LLMMessage(
                role=MessageRole.SYSTEM,
                content=system_prompt
            ))
        
        # Add conversation history
        if conversation_history:
            messages.extend(conversation_history)
        
        # Add current message
        messages.append(LLMMessage(
            role=MessageRole.USER,
            content=message
        ))
        
        return await self._client.generate(messages, **kwargs)
    
    async def generate(
        self,
        messages: List[LLMMessage],
        **kwargs
    ) -> LLMResponse:
        """Generate response from messages."""
        return await self._client.generate(messages, **kwargs)
    
    async def stream(
        self,
        messages: List[LLMMessage],
        **kwargs
    ) -> AsyncIterator[str]:
        """Stream response tokens."""
        async for token in self._client.stream(messages, **kwargs):
            yield token
    
    async def stream_chat(
        self,
        message: str,
        conversation_history: Optional[List[LLMMessage]] = None,
        system_prompt: Optional[str] = None,
        **kwargs
    ) -> AsyncIterator[str]:
        """Stream chat response."""
        messages = []
        
        if system_prompt:
            messages.append(LLMMessage(
                role=MessageRole.SYSTEM,
                content=system_prompt
            ))
        
        if conversation_history:
            messages.extend(conversation_history)
        
        messages.append(LLMMessage(
            role=MessageRole.USER,
            content=message
        ))
        
        async for token in self._client.stream(messages, **kwargs):
            yield token


class ConversationManager:
    """Manages conversation state and history."""
    
    def __init__(self, max_history: int = 50):
        self.messages: List[LLMMessage] = []
        self.max_history = max_history
    
    def add_message(self, role: MessageRole, content: str) -> None:
        """Add a message to conversation history."""
        self.messages.append(LLMMessage(role=role, content=content))
        self._trim_history()
    
    def add_user_message(self, content: str) -> None:
        """Add user message."""
        self.add_message(MessageRole.USER, content)
    
    def add_assistant_message(self, content: str) -> None:
        """Add assistant message."""
        self.add_message(MessageRole.ASSISTANT, content)
    
    def get_messages(self, include_system: bool = True) -> List[LLMMessage]:
        """Get conversation messages."""
        if include_system:
            return self.messages.copy()
        return [msg for msg in self.messages if msg.role != MessageRole.SYSTEM]
    
    def clear(self) -> None:
        """Clear conversation history."""
        self.messages.clear()
    
    def _trim_history(self) -> None:
        """Trim history to max length, preserving system messages."""
        if len(self.messages) <= self.max_history:
            return
        
        system_messages = [msg for msg in self.messages if msg.role == MessageRole.SYSTEM]
        other_messages = [msg for msg in self.messages if msg.role != MessageRole.SYSTEM]
        
        # Keep most recent messages
        keep_count = self.max_history - len(system_messages)
        if keep_count > 0:
            other_messages = other_messages[-keep_count:]
        
        self.messages = system_messages + other_messages
    
    def to_json(self) -> str:
        """Serialize conversation to JSON."""
        data = {
            "messages": [
                {
                    "role": msg.role.value,
                    "content": msg.content,
                    "metadata": msg.metadata
                }
                for msg in self.messages
            ]
        }
        return json.dumps(data, indent=2)
    
    @classmethod
    def from_json(cls, json_str: str) -> "ConversationManager":
        """Load conversation from JSON."""
        data = json.loads(json_str)
        manager = cls()
        
        for msg_data in data["messages"]:
            manager.messages.append(LLMMessage(
                role=MessageRole(msg_data["role"]),
                content=msg_data["content"],
                metadata=msg_data.get("metadata")
            ))
        
        return manager


# Example usage and testing
if __name__ == "__main__":
    import os
    
    async def main():
        """Example usage of the LLM client."""
        
        # Configuration
        config = LLMConfig(
            provider=ModelProvider.ANTHROPIC,
            model="claude-3-5-sonnet-20241022",
            api_key=os.getenv("ANTHROPIC_API_KEY"),
            temperature=0.7,
            max_tokens=1000
        )
        
        # Create client
        client = LLMClient(config)
        
        # Example 1: Simple chat
        print("=== Simple Chat ===")
        response = await client.chat(
            message="What is the capital of France?",
            system_prompt="You are a helpful geography teacher."
        )
        print(f"Response: {response.content}")
        print(f"Tokens used: {response.usage}")
        
        # Example 2: Conversation with history
        print("\n=== Conversation with History ===")
        conversation = ConversationManager()
        conversation.add_user_message("Hello, I'm learning about Python.")
        conversation.add_assistant_message("Great! Python is a wonderful language. What would you like to know?")
        
        response = await client.chat(
            message="Can you explain list comprehensions?",
            conversation_history=conversation.get_messages()
        )
        print(f"Response: {response.content}")
        
        # Example 3: Streaming response
        print("\n=== Streaming Response ===")
        print("Streaming response: ", end="")
        async for token in client.stream_chat(
            message="Write a short poem about coding.",
            system_prompt="You are a creative poet."
        ):
            print(token, end="", flush=True)
        print("\n")
        
        # Example 4: Error handling
        print("\n=== Error Handling ===")
        try:
            # This will fail if API key is invalid
            invalid_config = LLMConfig(
                provider=ModelProvider.ANTHROPIC,
                model="claude-3-5-sonnet-20241022",
                api_key="invalid-key"
            )
            invalid_client = LLMClient(invalid_config)
            await invalid_client.chat("Test message")
        except LLMError as e:
            print(f"
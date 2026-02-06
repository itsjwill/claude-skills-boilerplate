"""
Production-ready chain implementations for Claude Skills toolkit.

This module provides various chain patterns for building complex AI workflows
with Claude, including sequential chains, conditional chains, and parallel execution.
"""

import asyncio
import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Dict, List, Optional, Union, TypeVar, Generic
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import time
from pathlib import Path

from .llm_client import ClaudeClient, ClaudeResponse

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

T = TypeVar('T')
R = TypeVar('R')


class ChainStatus(Enum):
    """Chain execution status."""
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


@dataclass
class ChainContext:
    """Context object passed between chain steps."""
    data: Dict[str, Any] = field(default_factory=dict)
    metadata: Dict[str, Any] = field(default_factory=dict)
    history: List[Dict[str, Any]] = field(default_factory=list)
    
    def add_step_result(self, step_name: str, result: Any, execution_time: float = 0.0) -> None:
        """Add a step result to the context history."""
        self.history.append({
            "step": step_name,
            "result": result,
            "execution_time": execution_time,
            "timestamp": time.time()
        })
    
    def get_last_result(self) -> Any:
        """Get the result from the last executed step."""
        return self.history[-1]["result"] if self.history else None
    
    def get_step_result(self, step_name: str) -> Optional[Any]:
        """Get result from a specific step by name."""
        for entry in reversed(self.history):
            if entry["step"] == step_name:
                return entry["result"]
        return None


class BaseChain(ABC, Generic[T, R]):
    """Abstract base class for all chains."""
    
    def __init__(self, name: str = ""):
        self.name = name or self.__class__.__name__
        self.status = ChainStatus.PENDING
        self._error: Optional[Exception] = None
    
    @abstractmethod
    async def execute(self, input_data: T, context: Optional[ChainContext] = None) -> R:
        """Execute the chain with given input data."""
        pass
    
    def __or__(self, other: 'BaseChain') -> 'SequentialChain':
        """Allow chaining with | operator."""
        return SequentialChain([self, other])


class LLMStep(BaseChain[str, ClaudeResponse]):
    """A single LLM interaction step."""
    
    def __init__(
        self,
        client: ClaudeClient,
        system_prompt: str = "",
        model: str = "claude-3-sonnet-20240229",
        max_tokens: int = 1000,
        temperature: float = 0.7,
        name: str = ""
    ):
        super().__init__(name)
        self.client = client
        self.system_prompt = system_prompt
        self.model = model
        self.max_tokens = max_tokens
        self.temperature = temperature
    
    async def execute(self, input_data: str, context: Optional[ChainContext] = None) -> ClaudeResponse:
        """Execute the LLM step."""
        try:
            self.status = ChainStatus.RUNNING
            start_time = time.time()
            
            # Format input with context if available
            formatted_input = self._format_input(input_data, context)
            
            response = await self.client.generate_response(
                prompt=formatted_input,
                system_prompt=self.system_prompt,
                model=self.model,
                max_tokens=self.max_tokens,
                temperature=self.temperature
            )
            
            execution_time = time.time() - start_time
            
            if context:
                context.add_step_result(self.name, response, execution_time)
            
            self.status = ChainStatus.COMPLETED
            return response
            
        except Exception as e:
            self.status = ChainStatus.FAILED
            self._error = e
            logger.error(f"LLM step '{self.name}' failed: {e}")
            raise
    
    def _format_input(self, input_data: str, context: Optional[ChainContext]) -> str:
        """Format input data with context information."""
        if not context or not context.history:
            return input_data
        
        # Add context from previous steps if available
        context_info = ""
        if len(context.history) > 0:
            last_result = context.get_last_result()
            if isinstance(last_result, ClaudeResponse):
                context_info = f"\nPrevious response: {last_result.content}\n"
        
        return f"{context_info}{input_data}"


class SequentialChain(BaseChain[Any, Any]):
    """Execute multiple chains in sequence."""
    
    def __init__(self, steps: List[BaseChain], name: str = ""):
        super().__init__(name)
        self.steps = steps
    
    async def execute(self, input_data: Any, context: Optional[ChainContext] = None) -> Any:
        """Execute all steps sequentially."""
        try:
            self.status = ChainStatus.RUNNING
            
            if context is None:
                context = ChainContext()
            
            current_input = input_data
            
            for i, step in enumerate(self.steps):
                logger.info(f"Executing step {i+1}/{len(self.steps)}: {step.name}")
                
                result = await step.execute(current_input, context)
                
                # Use the result as input for the next step
                if isinstance(result, ClaudeResponse):
                    current_input = result.content
                else:
                    current_input = result
            
            self.status = ChainStatus.COMPLETED
            return context.get_last_result()
            
        except Exception as e:
            self.status = ChainStatus.FAILED
            self._error = e
            logger.error(f"Sequential chain '{self.name}' failed at step: {e}")
            raise
    
    def add_step(self, step: BaseChain) -> 'SequentialChain':
        """Add a step to the chain."""
        self.steps.append(step)
        return self
    
    def __or__(self, other: BaseChain) -> 'SequentialChain':
        """Add another step with | operator."""
        return self.add_step(other)


class ParallelChain(BaseChain[Any, List[Any]]):
    """Execute multiple chains in parallel."""
    
    def __init__(self, steps: List[BaseChain], max_workers: int = 4, name: str = ""):
        super().__init__(name)
        self.steps = steps
        self.max_workers = max_workers
    
    async def execute(self, input_data: Any, context: Optional[ChainContext] = None) -> List[Any]:
        """Execute all steps in parallel."""
        try:
            self.status = ChainStatus.RUNNING
            
            if context is None:
                context = ChainContext()
            
            # Create separate contexts for each parallel execution
            contexts = [ChainContext(data=context.data.copy()) for _ in self.steps]
            
            # Execute all steps concurrently
            tasks = [
                step.execute(input_data, ctx) 
                for step, ctx in zip(self.steps, contexts)
            ]
            
            results = await asyncio.gather(*tasks, return_exceptions=True)
            
            # Process results and handle exceptions
            processed_results = []
            for i, (result, step, ctx) in enumerate(zip(results, self.steps, contexts)):
                if isinstance(result, Exception):
                    logger.error(f"Parallel step '{step.name}' failed: {result}")
                    processed_results.append(None)
                else:
                    processed_results.append(result)
                    # Merge context back
                    context.history.extend(ctx.history)
            
            self.status = ChainStatus.COMPLETED
            return processed_results
            
        except Exception as e:
            self.status = ChainStatus.FAILED
            self._error = e
            logger.error(f"Parallel chain '{self.name}' failed: {e}")
            raise


class ConditionalChain(BaseChain[Any, Any]):
    """Execute chains based on conditions."""
    
    def __init__(
        self,
        condition: Callable[[Any, ChainContext], bool],
        true_chain: BaseChain,
        false_chain: Optional[BaseChain] = None,
        name: str = ""
    ):
        super().__init__(name)
        self.condition = condition
        self.true_chain = true_chain
        self.false_chain = false_chain
    
    async def execute(self, input_data: Any, context: Optional[ChainContext] = None) -> Any:
        """Execute chain based on condition."""
        try:
            self.status = ChainStatus.RUNNING
            
            if context is None:
                context = ChainContext()
            
            # Evaluate condition
            should_execute_true = self.condition(input_data, context)
            
            if should_execute_true:
                result = await self.true_chain.execute(input_data, context)
            elif self.false_chain:
                result = await self.false_chain.execute(input_data, context)
            else:
                result = input_data  # Pass through if no false chain
            
            self.status = ChainStatus.COMPLETED
            return result
            
        except Exception as e:
            self.status = ChainStatus.FAILED
            self._error = e
            logger.error(f"Conditional chain '{self.name}' failed: {e}")
            raise


class LoopChain(BaseChain[Any, Any]):
    """Execute a chain multiple times with different conditions."""
    
    def __init__(
        self,
        chain: BaseChain,
        condition: Callable[[Any, ChainContext, int], bool],
        max_iterations: int = 10,
        name: str = ""
    ):
        super().__init__(name)
        self.chain = chain
        self.condition = condition
        self.max_iterations = max_iterations
    
    async def execute(self, input_data: Any, context: Optional[ChainContext] = None) -> Any:
        """Execute chain in a loop until condition is met."""
        try:
            self.status = ChainStatus.RUNNING
            
            if context is None:
                context = ChainContext()
            
            current_input = input_data
            iteration = 0
            
            while iteration < self.max_iterations:
                if not self.condition(current_input, context, iteration):
                    break
                
                result = await self.chain.execute(current_input, context)
                
                # Update input for next iteration
                if isinstance(result, ClaudeResponse):
                    current_input = result.content
                else:
                    current_input = result
                
                iteration += 1
            
            self.status = ChainStatus.COMPLETED
            return context.get_last_result()
            
        except Exception as e:
            self.status = ChainStatus.FAILED
            self._error = e
            logger.error(f"Loop chain '{self.name}' failed: {e}")
            raise


class ChainBuilder:
    """Builder class for creating complex chains."""
    
    def __init__(self, client: ClaudeClient):
        self.client = client
        self._steps: List[BaseChain] = []
    
    def add_llm_step(
        self,
        system_prompt: str,
        model: str = "claude-3-sonnet-20240229",
        max_tokens: int = 1000,
        temperature: float = 0.7,
        name: str = ""
    ) -> 'ChainBuilder':
        """Add an LLM step to the chain."""
        step = LLMStep(
            client=self.client,
            system_prompt=system_prompt,
            model=model,
            max_tokens=max_tokens,
            temperature=temperature,
            name=name
        )
        self._steps.append(step)
        return self
    
    def add_custom_step(self, step: BaseChain) -> 'ChainBuilder':
        """Add a custom step to the chain."""
        self._steps.append(step)
        return self
    
    def build_sequential(self, name: str = "") -> SequentialChain:
        """Build a sequential chain from added steps."""
        return SequentialChain(self._steps.copy(), name)
    
    def build_parallel(self, max_workers: int = 4, name: str = "") -> ParallelChain:
        """Build a parallel chain from added steps."""
        return ParallelChain(self._steps.copy(), max_workers, name)


class ChainRegistry:
    """Registry for managing and reusing chains."""
    
    def __init__(self):
        self._chains: Dict[str, BaseChain] = {}
    
    def register(self, name: str, chain: BaseChain) -> None:
        """Register a chain with a name."""
        self._chains[name] = chain
    
    def get(self, name: str) -> Optional[BaseChain]:
        """Get a registered chain by name."""
        return self._chains.get(name)
    
    def list_chains(self) -> List[str]:
        """List all registered chain names."""
        return list(self._chains.keys())
    
    def save_to_file(self, filepath: Union[str, Path]) -> None:
        """Save chain configurations to a file."""
        # This would require serialization logic for chains
        # Implementation depends on specific requirements
        pass
    
    def load_from_file(self, filepath: Union[str, Path]) -> None:
        """Load chain configurations from a file."""
        # This would require deserialization logic for chains
        # Implementation depends on specific requirements
        pass


# Global registry instance
chain_registry = ChainRegistry()


async def main():
    """Example usage of the chains module."""
    from .llm_client import ClaudeClient
    
    # Initialize client
    client = ClaudeClient()
    
    # Example 1: Simple sequential chain
    print("=== Sequential Chain Example ===")
    
    analyzer = LLMStep(
        client=client,
        system_prompt="You are a text analyzer. Analyze the given text and provide insights.",
        name="analyzer"
    )
    
    summarizer = LLMStep(
        client=client,
        system_prompt="You are a summarizer. Create a concise summary of the analysis.",
        name="summarizer"
    )
    
    sequential_chain = SequentialChain([analyzer, summarizer], "analysis_chain")
    
    context = ChainContext()
    result = await sequential_chain.execute(
        "Artificial intelligence is transforming industries worldwide.",
        context
    )
    
    print(f"Final result: {result}")
    print(f"Execution history: {len(context.history)} steps")
    
    # Example 2: Using ChainBuilder
    print("\n=== Chain Builder Example ===")
    
    builder = ChainBuilder(client)
    chain = (builder
             .add_llm_step("Extract key topics from the text.", name="topic_extractor")
             .add_llm_step("Rate the sentiment of the text.", name="sentiment_analyzer")
             .build_sequential("content_analysis"))
    
    result2 = await
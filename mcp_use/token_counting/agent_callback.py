"""
Agent token counter callback for real-time token tracking.

This module provides the AgentTokenCounterCallback class that implements
LangChain callback interface to capture events (LLM start/end, tool start/end)
and count tokens in real-time using the AdvancedTokenCounter.
"""

import logging
from typing import Any, Dict, List, Optional, Union
from uuid import UUID

from langchain.callbacks.base import BaseCallbackHandler
from langchain.schema import LLMResult

from .advanced_counter import AdvancedTokenCounter

logger = logging.getLogger(__name__)


class AgentTokenCounterCallback(BaseCallbackHandler):
    """
    LangChain callback that captures events and counts tokens in real-time.
    
    This callback integrates with AdvancedTokenCounter to provide step-by-step
    token tracking throughout agent execution.
    """
    
    def __init__(self, token_counter: AdvancedTokenCounter):
        """
        Initialize the callback with a token counter.
        
        Args:
            token_counter: AdvancedTokenCounter instance to use
        """
        super().__init__()
        self.token_counter = token_counter
        self.current_prompts: List[str] = []
        
        logger.debug("🔢 AgentTokenCounterCallback initialized")
    
    def on_llm_start(
        self,
        serialized: Dict[str, Any],
        prompts: List[str],
        *,
        run_id: UUID,
        parent_run_id: Optional[UUID] = None,
        tags: Optional[List[str]] = None,
        metadata: Optional[Dict[str, Any]] = None,
        **kwargs: Any,
    ) -> None:
        """
        Called when LLM starts running.
        
        This captures the input prompts and starts tracking the LLM call.
        
        Args:
            serialized: Serialized LLM configuration
            prompts: List of prompt strings going to LLM
            run_id: Unique identifier for this run
            parent_run_id: Parent run identifier
            tags: Optional tags
            metadata: Optional metadata
            **kwargs: Additional arguments
        """
        logger.debug(f"🧠 LLM start: {len(prompts)} prompts")
        
        # Store prompts for potential debugging
        self.current_prompts = prompts
        
        # Start LLM call tracking
        self.token_counter.start_llm_call(prompts)
    
    def on_llm_end(
        self,
        response: LLMResult,
        *,
        run_id: UUID,
        parent_run_id: Optional[UUID] = None,
        tags: Optional[List[str]] = None,
        **kwargs: Any,
    ) -> None:
        """
        Called when LLM finishes running.
        
        This captures the response and finishes tracking the LLM call,
        extracting real tokens from API metadata if available.
        
        Args:
            response: LLM response object
            run_id: Unique identifier for this run
            parent_run_id: Parent run identifier
            tags: Optional tags
            **kwargs: Additional arguments
        """
        logger.debug("✅ LLM end: processing response")
        
        # Finish LLM call tracking with response
        self.token_counter.finish_llm_call(response)
    
    def on_llm_error(
        self,
        error: Union[Exception, KeyboardInterrupt],
        *,
        run_id: UUID,
        parent_run_id: Optional[UUID] = None,
        tags: Optional[List[str]] = None,
        **kwargs: Any,
    ) -> None:
        """
        Called when LLM encounters an error.
        
        Args:
            error: The error that occurred
            run_id: Unique identifier for this run
            parent_run_id: Parent run identifier
            tags: Optional tags
            **kwargs: Additional arguments
        """
        logger.debug(f"❌ LLM error: {error}")
        
        # Still try to finish the LLM call with empty response
        if self.token_counter.current_llm_call:
            # Create a minimal response object for error case
            class ErrorResponse:
                def __init__(self):
                    self.generations = [[]]
                    self.llm_output = None
                    self.usage_metadata = None
            
            self.token_counter.finish_llm_call(ErrorResponse())
    
    def on_tool_start(
        self,
        serialized: Dict[str, Any],
        input_str: str,
        *,
        run_id: UUID,
        parent_run_id: Optional[UUID] = None,
        tags: Optional[List[str]] = None,
        metadata: Optional[Dict[str, Any]] = None,
        **kwargs: Any,
    ) -> None:
        """
        Called when a tool starts running.
        
        This captures the tool name and input arguments.
        
        Args:
            serialized: Serialized tool configuration
            input_str: Tool input as string
            run_id: Unique identifier for this run
            parent_run_id: Parent run identifier
            tags: Optional tags
            metadata: Optional metadata
            **kwargs: Additional arguments
        """
        # Extract tool name from serialized data
        tool_name = serialized.get('name', serialized.get('id', 'unknown_tool'))
        
        logger.debug(f"🔧 Tool start: {tool_name}")
        
        # Start tool call tracking
        self.token_counter.start_tool_call(tool_name, input_str)
    
    def on_tool_end(
        self,
        output: str,
        *,
        run_id: UUID,
        parent_run_id: Optional[UUID] = None,
        tags: Optional[List[str]] = None,
        **kwargs: Any,
    ) -> None:
        """
        Called when a tool finishes running.
        
        This captures the tool output.
        
        Args:
            output: Tool output as string
            run_id: Unique identifier for this run
            parent_run_id: Parent run identifier
            tags: Optional tags
            **kwargs: Additional arguments
        """
        logger.debug("✅ Tool end: processing output")
        
        # Finish tool call tracking with output
        self.token_counter.finish_tool_call(output)
    
    def on_tool_error(
        self,
        error: Union[Exception, KeyboardInterrupt],
        *,
        run_id: UUID,
        parent_run_id: Optional[UUID] = None,
        tags: Optional[List[str]] = None,
        **kwargs: Any,
    ) -> None:
        """
        Called when a tool encounters an error.
        
        Args:
            error: The error that occurred
            run_id: Unique identifier for this run
            parent_run_id: Parent run identifier
            tags: Optional tags
            **kwargs: Additional arguments
        """
        logger.debug(f"❌ Tool error: {error}")
        
        # Still try to finish the tool call with error message
        if self.token_counter.current_tool_call:
            error_output = f"Error: {str(error)}"
            self.token_counter.finish_tool_call(error_output)
    
    def on_chain_start(
        self,
        serialized: Dict[str, Any],
        inputs: Dict[str, Any],
        *,
        run_id: UUID,
        parent_run_id: Optional[UUID] = None,
        tags: Optional[List[str]] = None,
        metadata: Optional[Dict[str, Any]] = None,
        **kwargs: Any,
    ) -> None:
        """
        Called when a chain starts running.
        
        For agent chains, this is where we can capture the user input
        and start a new interaction.
        
        Args:
            serialized: Serialized chain configuration
            inputs: Chain inputs
            run_id: Unique identifier for this run
            parent_run_id: Parent run identifier
            tags: Optional tags
            metadata: Optional metadata
            **kwargs: Additional arguments
        """
        # Check if this is the main agent chain (no parent)
        if parent_run_id is None:
            # Extract user input from chain inputs
            user_input = ""
            
            # Common input keys to check
            input_keys = ['input', 'question', 'query', 'text', 'human_input']
            
            for key in input_keys:
                if key in inputs and inputs[key]:
                    user_input = str(inputs[key])
                    break
            
            # If no standard key found, try to extract from any string value
            if not user_input:
                for value in inputs.values():
                    if isinstance(value, str) and value.strip():
                        user_input = value
                        break
            
            if user_input:
                logger.debug(f"🚀 Starting new interaction: '{user_input[:50]}...'")
                self.token_counter.start_interaction(user_input)
    
    def on_chain_end(
        self,
        outputs: Dict[str, Any],
        *,
        run_id: UUID,
        parent_run_id: Optional[UUID] = None,
        tags: Optional[List[str]] = None,
        **kwargs: Any,
    ) -> None:
        """
        Called when a chain finishes running.
        
        For agent chains, this is where we can capture the final response
        and finish the interaction.
        
        Args:
            outputs: Chain outputs
            run_id: Unique identifier for this run
            parent_run_id: Parent run identifier
            tags: Optional tags
            **kwargs: Additional arguments
        """
        # Check if this is the main agent chain (no parent)
        if parent_run_id is None and self.token_counter.current_interaction:
            # Extract final response from chain outputs
            final_response = ""
            
            # Common output keys to check
            output_keys = ['output', 'result', 'answer', 'text', 'response']
            
            for key in output_keys:
                if key in outputs and outputs[key]:
                    final_response = str(outputs[key])
                    break
            
            # If no standard key found, try to extract from any string value
            if not final_response:
                for value in outputs.values():
                    if isinstance(value, str) and value.strip():
                        final_response = value
                        break
            
            if final_response:
                logger.debug(f"✅ Finishing interaction with response: '{final_response[:50]}...'")
                self.token_counter.finish_interaction(final_response)
    
    def on_chain_error(
        self,
        error: Union[Exception, KeyboardInterrupt],
        *,
        run_id: UUID,
        parent_run_id: Optional[UUID] = None,
        tags: Optional[List[str]] = None,
        **kwargs: Any,
    ) -> None:
        """
        Called when a chain encounters an error.
        
        Args:
            error: The error that occurred
            run_id: Unique identifier for this run
            parent_run_id: Parent run identifier
            tags: Optional tags
            **kwargs: Additional arguments
        """
        logger.debug(f"❌ Chain error: {error}")
        
        # If this is the main chain and we have an active interaction, finish it
        if parent_run_id is None and self.token_counter.current_interaction:
            error_response = f"Error: {str(error)}"
            self.token_counter.finish_interaction(error_response)
    
    def on_agent_action(
        self,
        action: Any,
        *,
        run_id: UUID,
        parent_run_id: Optional[UUID] = None,
        tags: Optional[List[str]] = None,
        **kwargs: Any,
    ) -> None:
        """
        Called when an agent takes an action.
        
        Args:
            action: The action taken by the agent
            run_id: Unique identifier for this run
            parent_run_id: Parent run identifier
            tags: Optional tags
            **kwargs: Additional arguments
        """
        # This is called when agent decides to use a tool
        # The actual tool tracking happens in on_tool_start/end
        logger.debug(f"🎯 Agent action: {getattr(action, 'tool', 'unknown')}")
    
    def on_agent_finish(
        self,
        finish: Any,
        *,
        run_id: UUID,
        parent_run_id: Optional[UUID] = None,
        tags: Optional[List[str]] = None,
        **kwargs: Any,
    ) -> None:
        """
        Called when an agent finishes.
        
        Args:
            finish: The finish object from the agent
            run_id: Unique identifier for this run
            parent_run_id: Parent run identifier
            tags: Optional tags
            **kwargs: Additional arguments
        """
        # Agent finish is handled by chain_end
        logger.debug("🏁 Agent finish")
    
    def on_text(
        self,
        text: str,
        *,
        run_id: UUID,
        parent_run_id: Optional[UUID] = None,
        tags: Optional[List[str]] = None,
        **kwargs: Any,
    ) -> None:
        """
        Called when arbitrary text is logged.
        
        Args:
            text: The text that was logged
            run_id: Unique identifier for this run
            parent_run_id: Parent run identifier
            tags: Optional tags
            **kwargs: Additional arguments
        """
        # We don't need to track arbitrary text
        pass
    
    def get_current_interaction_summary(self) -> Optional[Dict[str, Any]]:
        """
        Get summary of current interaction.
        
        Returns:
            Dictionary with current interaction details or None
        """
        if not self.token_counter.current_interaction:
            return None
        
        interaction = self.token_counter.current_interaction
        
        return {
            'user_input': interaction.user_input,
            'user_input_tokens': interaction.user_input_tokens,
            'llm_calls': len(interaction.llm_calls),
            'tool_calls': len(interaction.tool_calls),
            'duration': interaction.duration,
            'status': 'active'
        }
    
    def get_session_summary(self) -> Dict[str, Any]:
        """
        Get comprehensive session summary.
        
        Returns:
            Dictionary with session statistics
        """
        return self.token_counter.get_session_summary()
    
    def print_interaction_tokens(self) -> None:
        """Print current interaction token breakdown."""
        self.token_counter.print_interaction_tokens()
    
    def print_session_tokens(self) -> None:
        """Print session token statistics."""
        self.token_counter.print_session_tokens()
    
    def count_memory_tokens(self, messages: List[Any]) -> int:
        """
        Count tokens in memory messages.
        
        Args:
            messages: List of message objects
            
        Returns:
            Total tokens in memory
        """
        return self.token_counter.count_memory_tokens(messages)


class TokenCountingMixin:
    """
    Mixin class to add token counting capabilities to agents.
    
    This provides convenient methods for token counting commands.
    """
    
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.token_counter = AdvancedTokenCounter()
        self.token_callback = AgentTokenCounterCallback(self.token_counter)
    
    def handle_token_command(self, command: str) -> str:
        """
        Handle token counting commands.
        
        Args:
            command: Command string ('tokens', 'stats', 'memory', etc.)
            
        Returns:
            Response string
        """
        command = command.lower().strip()
        
        if command in ['tokens', 'stats']:
            # Print session statistics
            self.token_callback.print_session_tokens()
            return "Session token statistics displayed above."
        
        elif command == 'interaction':
            # Print current interaction
            self.token_callback.print_interaction_tokens()
            return "Current interaction token breakdown displayed above."
        
        elif command == 'memory':
            # Count tokens in memory
            if hasattr(self, 'memory') and hasattr(self.memory, 'messages'):
                memory_tokens = self.token_callback.count_memory_tokens(self.memory.messages)
                return f"Memory contains {memory_tokens:,} tokens across {len(self.memory.messages)} messages."
            else:
                return "No memory available to analyze."
        
        elif command == 'summary':
            # Get session summary
            summary = self.token_callback.get_session_summary()
            return f"Session Summary: {summary['total_interactions']} interactions, {summary['total_tokens']:,} total tokens"
        
        elif command == 'help':
            return """Available token commands:
- 'tokens' or 'stats': Show session token statistics
- 'interaction': Show current interaction breakdown  
- 'memory': Count tokens in conversation memory
- 'summary': Get brief session summary
- 'help': Show this help message"""
        
        else:
            return f"Unknown token command: '{command}'. Use 'help' for available commands."

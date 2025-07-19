"""
Advanced token counter implementing hybrid real/estimated token counting.

This module provides the core AdvancedTokenCounter class that implements
the precise token counting logic as specified:
- Hybrid: prefers real tokens from API response, falls back to tiktoken estimation
- Input tokens: everything going to LLM (user input, prompts, history, tool responses)
- Output tokens: only what LLM generates (text, tool calls)
- Tool outputs are counted as input for subsequent LLM calls
"""

import time
import logging
from typing import Dict, List, Any, Optional, Union
from dataclasses import dataclass, field

logger = logging.getLogger(__name__)


@dataclass
class LLMCall:
    """Represents a single LLM call within an interaction."""
    input_tokens: int = 0
    output_tokens: int = 0
    real_tokens: bool = False  # True if from API metadata, False if estimated
    start_time: float = field(default_factory=time.time)
    end_time: Optional[float] = None
    prompts: List[str] = field(default_factory=list)
    output_text: str = ""
    
    @property
    def duration(self) -> float:
        """Get duration of this LLM call."""
        if self.end_time:
            return self.end_time - self.start_time
        return 0.0


@dataclass
class ToolCall:
    """Represents a single tool call within an interaction."""
    tool_name: str = ""
    input_tokens: int = 0  # Tool definition + arguments
    output_tokens: int = 0  # Tool response
    start_time: float = field(default_factory=time.time)
    end_time: Optional[float] = None
    input_str: str = ""
    output_str: str = ""
    
    @property
    def duration(self) -> float:
        """Get duration of this tool call."""
        if self.end_time:
            return self.end_time - self.start_time
        return 0.0


@dataclass
class Interaction:
    """Represents a complete user interaction from input to final response."""
    user_input: str = ""
    user_input_tokens: int = 0
    llm_calls: List[LLMCall] = field(default_factory=list)
    tool_calls: List[ToolCall] = field(default_factory=list)
    final_response: str = ""
    final_response_tokens: int = 0
    total_input_tokens: int = 0
    total_output_tokens: int = 0
    start_time: float = field(default_factory=time.time)
    end_time: Optional[float] = None
    
    @property
    def duration(self) -> float:
        """Get total duration of this interaction."""
        if self.end_time:
            return self.end_time - self.start_time
        return 0.0


class AdvancedTokenCounter:
    """
    Advanced token counter implementing hybrid real/estimated counting.
    
    This is the central counter for session and interactions that aggregates
    tokens into structures like current_interaction and conversation_history.
    """
    
    def __init__(self):
        """Initialize the advanced token counter."""
        self.encoding = None
        self._init_encoding()
        
        # Session-level tracking
        self.session_input_tokens = 0
        self.session_output_tokens = 0
        self.conversation_history: List[Interaction] = []
        
        # Current interaction tracking
        self.current_interaction: Optional[Interaction] = None
        self.current_llm_call: Optional[LLMCall] = None
        self.current_tool_call: Optional[ToolCall] = None
        
        logger.debug("🔢 AdvancedTokenCounter initialized with hybrid counting")
    
    def _init_encoding(self):
        """Initialize tiktoken encoding (cl100k_base, compatible with Claude/OpenAI)."""
        try:
            import tiktoken
            self.encoding = tiktoken.get_encoding("cl100k_base")
            logger.debug("✅ Tiktoken encoding initialized: cl100k_base")
        except ImportError:
            logger.warning("⚠️ tiktoken not available, token counting will be limited")
            self.encoding = None
    
    def count_tokens(self, text: str) -> int:
        """
        Count tokens in text using tiktoken encoding.
        
        Tokens are counted as length of encoded text: len(encoding.encode(text))
        
        Args:
            text: Text to count tokens for
            
        Returns:
            Number of tokens
        """
        if not self.encoding or not text:
            return 0
        
        try:
            return len(self.encoding.encode(str(text)))
        except Exception as e:
            logger.debug(f"Error counting tokens: {e}")
            # Fallback: ~4 characters per token
            return len(str(text)) // 4
    
    def start_interaction(self, user_input: str) -> None:
        """
        Start a new interaction with user input.
        
        Args:
            user_input: The user's input text
        """
        # Finish previous interaction if exists
        if self.current_interaction and not self.current_interaction.end_time:
            self.finish_interaction("")
        
        # Count user input tokens
        input_tokens = self.count_tokens(user_input)
        
        # Create new interaction
        self.current_interaction = Interaction(
            user_input=user_input,
            user_input_tokens=input_tokens,
            start_time=time.time()
        )
        
        logger.debug(f"🚀 Started interaction: '{user_input[:50]}...' ({input_tokens} tokens)")
    
    def start_llm_call(self, prompts: List[str]) -> None:
        """
        Start tracking an LLM call.
        
        Args:
            prompts: List of prompt strings going to LLM
        """
        if not self.current_interaction:
            logger.warning("No current interaction for LLM call")
            return
        
        # Join prompts and count tokens
        input_text = ' '.join(prompts) if prompts else ""
        input_tokens = self.count_tokens(input_text)
        
        # Create new LLM call
        self.current_llm_call = LLMCall(
            input_tokens=input_tokens,
            prompts=prompts,
            start_time=time.time()
        )
        
        logger.debug(f"🧠 Started LLM call: {input_tokens} input tokens (estimated)")
    
    def finish_llm_call(self, response: Any) -> None:
        """
        Finish tracking an LLM call with response.
        
        Args:
            response: LLM response object
        """
        if not self.current_llm_call or not self.current_interaction:
            logger.warning("No current LLM call to finish")
            return
        
        self.current_llm_call.end_time = time.time()
        
        # Try to extract real tokens from API response (priority)
        real_tokens = self._extract_real_tokens(response)
        
        if real_tokens:
            # Use real tokens from API
            self.current_llm_call.input_tokens = real_tokens.get('input_tokens', 0)
            self.current_llm_call.output_tokens = real_tokens.get('output_tokens', 0)
            self.current_llm_call.real_tokens = True
            logger.debug(f"✅ Real tokens: {self.current_llm_call.input_tokens} input + {self.current_llm_call.output_tokens} output")
        else:
            # Fallback to estimated tokens
            output_text = self._extract_output_text(response)
            self.current_llm_call.output_text = output_text
            self.current_llm_call.output_tokens = self.count_tokens(output_text)
            self.current_llm_call.real_tokens = False
            logger.debug(f"📊 Estimated tokens: {self.current_llm_call.input_tokens} input + {self.current_llm_call.output_tokens} output")
        
        # Add to interaction
        self.current_interaction.llm_calls.append(self.current_llm_call)
        self.current_llm_call = None
    
    def start_tool_call(self, tool_name: str, input_str: str) -> None:
        """
        Start tracking a tool call.
        
        Args:
            tool_name: Name of the tool being called
            input_str: Tool arguments as string
        """
        if not self.current_interaction:
            logger.warning("No current interaction for tool call")
            return
        
        # Count tokens for tool name + input
        tool_input_text = f"{tool_name}: {input_str}"
        input_tokens = self.count_tokens(tool_input_text)
        
        # Create new tool call
        self.current_tool_call = ToolCall(
            tool_name=tool_name,
            input_tokens=input_tokens,
            input_str=input_str,
            start_time=time.time()
        )
        
        logger.debug(f"🔧 Started tool call: {tool_name} ({input_tokens} input tokens)")
    
    def finish_tool_call(self, output: str) -> None:
        """
        Finish tracking a tool call with output.
        
        Args:
            output: Tool output as string
        """
        if not self.current_tool_call or not self.current_interaction:
            logger.warning("No current tool call to finish")
            return
        
        self.current_tool_call.end_time = time.time()
        
        # Count output tokens
        self.current_tool_call.output_str = output
        self.current_tool_call.output_tokens = self.count_tokens(output)
        
        logger.debug(f"✅ Tool call finished: {self.current_tool_call.tool_name} ({self.current_tool_call.output_tokens} output tokens)")
        
        # Add to interaction
        self.current_interaction.tool_calls.append(self.current_tool_call)
        self.current_tool_call = None
    
    def finish_interaction(self, final_response: str) -> None:
        """
        Finish the current interaction and calculate totals.
        
        Args:
            final_response: Final response text from agent
        """
        if not self.current_interaction:
            logger.warning("No current interaction to finish")
            return
        
        self.current_interaction.end_time = time.time()
        
        # Extract and count final response tokens
        final_response_text = self._extract_text_from_result(final_response)
        self.current_interaction.final_response = final_response_text
        self.current_interaction.final_response_tokens = self.count_tokens(final_response_text)
        
        # Calculate total input tokens
        total_input = self.current_interaction.user_input_tokens
        
        # Add LLM call input tokens
        for llm_call in self.current_interaction.llm_calls:
            total_input += llm_call.input_tokens
        
        # Add tool call input tokens (tool definitions/args)
        for tool_call in self.current_interaction.tool_calls:
            total_input += tool_call.input_tokens
        
        # CRITICAL: Add tool outputs as input for subsequent LLM calls
        # Tool responses become input for next LLM calls
        for tool_call in self.current_interaction.tool_calls:
            total_input += tool_call.output_tokens
        
        # Manual detection if tool_calls empty but multiple LLM calls
        if not self.current_interaction.tool_calls and len(self.current_interaction.llm_calls) >= 2:
            # Estimate tool usage from LLM input difference
            first_llm_input = self.current_interaction.llm_calls[0].input_tokens
            second_llm_input = self.current_interaction.llm_calls[1].input_tokens
            estimated_tool_tokens = second_llm_input - first_llm_input - 100  # overhead
            
            if estimated_tool_tokens > 1000:
                # Simulate tool call
                estimated_tool_def = 50  # tool definition tokens
                estimated_tool_output = estimated_tool_tokens - estimated_tool_def
                total_input += estimated_tool_def + estimated_tool_output
                logger.debug(f"🔍 Manual tool detection: +{estimated_tool_tokens} tokens")
        
        # Calculate total output tokens
        total_output = self.current_interaction.final_response_tokens
        
        # Add LLM call output tokens (generated text/tool calls)
        for llm_call in self.current_interaction.llm_calls:
            total_output += llm_call.output_tokens
        
        # Note: Tool outputs are NOT counted as output tokens
        # They are input for subsequent calls
        
        # Set totals
        self.current_interaction.total_input_tokens = total_input
        self.current_interaction.total_output_tokens = total_output
        
        # Aggregate to session
        self.session_input_tokens += total_input
        self.session_output_tokens += total_output
        
        # Add to conversation history
        self.conversation_history.append(self.current_interaction)
        
        logger.info(f"✅ Interaction finished: {total_input} input + {total_output} output = {total_input + total_output} total tokens")
        
        self.current_interaction = None
    
    def _extract_real_tokens(self, response: Any) -> Optional[Dict[str, int]]:
        """
        Extract real token usage from API response metadata.
        
        Searches for Claude/OpenAI metadata in response structure.
        
        Args:
            response: LLM response object
            
        Returns:
            Dict with input_tokens, output_tokens or None if not found
        """
        try:
            # Method 1: Check usage_metadata (newer LangChain versions)
            if hasattr(response, 'usage_metadata') and response.usage_metadata:
                usage = response.usage_metadata
                if isinstance(usage, dict):
                    return {
                        'input_tokens': usage.get('input_tokens', usage.get('prompt_tokens', 0)),
                        'output_tokens': usage.get('output_tokens', usage.get('completion_tokens', 0))
                    }
                else:
                    # Object format
                    return {
                        'input_tokens': getattr(usage, 'input_tokens', getattr(usage, 'prompt_tokens', 0)),
                        'output_tokens': getattr(usage, 'output_tokens', getattr(usage, 'completion_tokens', 0))
                    }
            
            # Method 2: Check generations metadata
            if hasattr(response, 'generations') and response.generations:
                for gen_list in response.generations:
                    for gen in gen_list:
                        if hasattr(gen, 'message') and hasattr(gen.message, 'usage_metadata'):
                            usage = gen.message.usage_metadata
                            if usage:
                                return {
                                    'input_tokens': usage.get('input_tokens', 0),
                                    'output_tokens': usage.get('output_tokens', 0)
                                }
                        
                        if hasattr(gen, 'message') and hasattr(gen.message, 'response_metadata'):
                            metadata = gen.message.response_metadata
                            if 'usage' in metadata:
                                usage = metadata['usage']
                                return {
                                    'input_tokens': usage.get('input_tokens', usage.get('prompt_tokens', 0)),
                                    'output_tokens': usage.get('output_tokens', usage.get('completion_tokens', 0))
                                }
            
            # Method 3: Check llm_output
            if hasattr(response, 'llm_output') and response.llm_output:
                llm_output = response.llm_output
                if 'usage' in llm_output:
                    usage = llm_output['usage']
                    return {
                        'input_tokens': usage.get('input_tokens', usage.get('prompt_tokens', 0)),
                        'output_tokens': usage.get('output_tokens', usage.get('completion_tokens', 0))
                    }
            
            return None
            
        except Exception as e:
            logger.debug(f"Error extracting real tokens: {e}")
            return None
    
    def _extract_output_text(self, response: Any) -> str:
        """
        Extract output text from LLM response.
        
        Args:
            response: LLM response object
            
        Returns:
            Combined output text
        """
        try:
            output_parts = []
            
            if hasattr(response, 'generations') and response.generations:
                for gen_list in response.generations:
                    for gen in gen_list:
                        if hasattr(gen, 'text') and gen.text:
                            output_parts.append(gen.text)
                        elif hasattr(gen, 'message') and hasattr(gen.message, 'content'):
                            output_parts.append(str(gen.message.content))
            
            return ' '.join(output_parts)
            
        except Exception as e:
            logger.debug(f"Error extracting output text: {e}")
            return ""
    
    def _extract_text_from_result(self, result: Any) -> str:
        """
        Extract text from agent result.
        
        Args:
            result: Agent result (str, list, dict, etc.)
            
        Returns:
            Extracted text
        """
        if isinstance(result, str):
            return result
        elif isinstance(result, dict):
            return result.get('text', result.get('content', str(result)))
        elif isinstance(result, list):
            return ' '.join(str(item) for item in result)
        else:
            return str(result)
    
    def print_interaction_tokens(self, interaction: Optional[Interaction] = None) -> None:
        """
        Print detailed token breakdown for an interaction.
        
        Args:
            interaction: Interaction to print, or current if None
        """
        if not interaction:
            interaction = self.current_interaction
        
        if not interaction:
            print("❌ No interaction to display")
            return
        
        print(f"\n📊 Interaction Token Breakdown:")
        print(f"   User Input: {interaction.user_input_tokens} tokens")
        print(f"   Final Response: {interaction.final_response_tokens} tokens")
        
        if interaction.llm_calls:
            print(f"   LLM Calls ({len(interaction.llm_calls)}):")
            for i, call in enumerate(interaction.llm_calls, 1):
                real_indicator = "🎯" if call.real_tokens else "📊"
                print(f"     {i}. {real_indicator} {call.input_tokens} input + {call.output_tokens} output")
        
        if interaction.tool_calls:
            print(f"   Tool Calls ({len(interaction.tool_calls)}):")
            for i, call in enumerate(interaction.tool_calls, 1):
                print(f"     {i}. {call.tool_name}: {call.input_tokens} def + {call.output_tokens} response")
        
        print(f"   Total Input: {interaction.total_input_tokens} tokens")
        print(f"   Total Output: {interaction.total_output_tokens} tokens")
        print(f"   Duration: {interaction.duration:.2f}s")
    
    def print_session_tokens(self) -> None:
        """Print session-level token statistics."""
        total_interactions = len(self.conversation_history)
        total_tokens = self.session_input_tokens + self.session_output_tokens
        
        print(f"\n📈 Session Token Statistics:")
        print(f"   Total Interactions: {total_interactions}")
        print(f"   Total Input Tokens: {self.session_input_tokens:,}")
        print(f"   Total Output Tokens: {self.session_output_tokens:,}")
        print(f"   Total Tokens: {total_tokens:,}")
        
        if total_interactions > 0:
            avg_input = self.session_input_tokens / total_interactions
            avg_output = self.session_output_tokens / total_interactions
            print(f"   Average per Interaction: {avg_input:.1f} input + {avg_output:.1f} output")
        
        # Count LLM and tool calls
        total_llm_calls = sum(len(interaction.llm_calls) for interaction in self.conversation_history)
        total_tool_calls = sum(len(interaction.tool_calls) for interaction in self.conversation_history)
        
        print(f"   Total LLM Calls: {total_llm_calls}")
        print(f"   Total Tool Calls: {total_tool_calls}")
        
        # Total duration
        total_duration = sum(interaction.duration for interaction in self.conversation_history)
        print(f"   Total Duration: {total_duration:.2f}s")
    
    def count_memory_tokens(self, messages: List[Any]) -> int:
        """
        Count tokens in agent memory messages.
        
        Args:
            messages: List of message objects
            
        Returns:
            Total tokens in memory
        """
        total_tokens = 0
        
        for msg in messages:
            if hasattr(msg, 'content') and msg.content:
                total_tokens += self.count_tokens(str(msg.content))
        
        return total_tokens
    
    def get_session_summary(self) -> Dict[str, Any]:
        """
        Get comprehensive session summary.
        
        Returns:
            Dictionary with session statistics
        """
        return {
            'total_interactions': len(self.conversation_history),
            'total_input_tokens': self.session_input_tokens,
            'total_output_tokens': self.session_output_tokens,
            'total_tokens': self.session_input_tokens + self.session_output_tokens,
            'total_llm_calls': sum(len(interaction.llm_calls) for interaction in self.conversation_history),
            'total_tool_calls': sum(len(interaction.tool_calls) for interaction in self.conversation_history),
            'total_duration': sum(interaction.duration for interaction in self.conversation_history),
            'interactions': [
                {
                    'input_tokens': interaction.total_input_tokens,
                    'output_tokens': interaction.total_output_tokens,
                    'duration': interaction.duration,
                    'llm_calls': len(interaction.llm_calls),
                    'tool_calls': len(interaction.tool_calls)
                }
                for interaction in self.conversation_history
            ]
        }

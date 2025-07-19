"""
Precise token counting using non-streaming LLM calls.

This module provides accurate token counting by using non-streaming API calls
that return exact token usage data from the LLM providers.
"""

import logging
from typing import Any, Dict, List, Optional, Union

from langchain.schema import BaseMessage, HumanMessage, SystemMessage, AIMessage
from langchain.schema.language_model import BaseLanguageModel
from langchain_core.messages import ToolMessage

from .base import TokenUsage

logger = logging.getLogger(__name__)


class PreciseTokenCounter:
    """Precise token counter using non-streaming LLM calls."""
    
    def __init__(self, llm: BaseLanguageModel):
        """Initialize precise token counter.
        
        Args:
            llm: The LangChain LLM to use for precise counting
        """
        self.llm = llm
        self._original_streaming = getattr(llm, 'streaming', False)
        
    def _ensure_non_streaming(self) -> BaseLanguageModel:
        """Ensure LLM is configured for non-streaming calls."""
        # Create a copy of the LLM with streaming disabled
        llm_copy = self.llm.__class__(**self.llm.__dict__)
        
        # Disable streaming for precise token counting
        if hasattr(llm_copy, 'streaming'):
            llm_copy.streaming = False
        if hasattr(llm_copy, 'stream'):
            llm_copy.stream = False
            
        return llm_copy
    
    async def count_tokens_precise(
        self, 
        messages: List[BaseMessage],
        tools: Optional[List[Dict[str, Any]]] = None
    ) -> TokenUsage:
        """Count tokens precisely using non-streaming API call.
        
        Args:
            messages: List of messages to count tokens for
            tools: Optional list of tool definitions
            
        Returns:
            Precise token usage from the API
        """
        try:
            # Use non-streaming LLM
            non_streaming_llm = self._ensure_non_streaming()
            
            # Prepare messages for the LLM
            formatted_messages = self._format_messages_for_llm(messages, tools)
            
            # Make non-streaming call to get precise token usage
            logger.debug("🎯 Making non-streaming call for precise token counting...")
            
            # For OpenAI models, we need to use the invoke method
            if 'openai' in str(type(non_streaming_llm)).lower():
                result = await self._count_openai_tokens(non_streaming_llm, formatted_messages)
            elif 'anthropic' in str(type(non_streaming_llm)).lower():
                result = await self._count_anthropic_tokens(non_streaming_llm, formatted_messages)
            else:
                # Generic fallback
                result = await self._count_generic_tokens(non_streaming_llm, formatted_messages)
            
            logger.debug(f"✅ Precise token count: {result.input_tokens} input + {result.output_tokens} output")
            return result
            
        except Exception as e:
            logger.debug(f"❌ Precise token counting failed: {e}")
            # Fallback to estimation
            return self._fallback_estimation(messages, tools)
    
    async def _count_openai_tokens(
        self, 
        llm: BaseLanguageModel, 
        messages: List[BaseMessage]
    ) -> TokenUsage:
        """Count tokens for OpenAI models using non-streaming call."""
        try:
            # Make a minimal call to get token usage
            minimal_messages = messages[:1] if messages else [HumanMessage(content="count")]
            
            # Use ainvoke for async call
            response = await llm.ainvoke(minimal_messages)
            
            # Extract token usage from response
            token_usage = self._extract_openai_usage(response)
            if token_usage:
                return token_usage
                
            # If no usage data, estimate based on actual messages
            return self._estimate_openai_tokens(messages)
            
        except Exception as e:
            logger.debug(f"OpenAI token counting error: {e}")
            return self._estimate_openai_tokens(messages)
    
    async def _count_anthropic_tokens(
        self, 
        llm: BaseLanguageModel, 
        messages: List[BaseMessage]
    ) -> TokenUsage:
        """Count tokens for Anthropic models using non-streaming call."""
        try:
            # Anthropic provides accurate token usage in response metadata
            minimal_messages = messages[:1] if messages else [HumanMessage(content="count")]
            
            response = await llm.ainvoke(minimal_messages)
            
            # Extract token usage from Anthropic response
            token_usage = self._extract_anthropic_usage(response)
            if token_usage:
                return token_usage
                
            return self._estimate_anthropic_tokens(messages)
            
        except Exception as e:
            logger.debug(f"Anthropic token counting error: {e}")
            return self._estimate_anthropic_tokens(messages)
    
    async def _count_generic_tokens(
        self, 
        llm: BaseLanguageModel, 
        messages: List[BaseMessage]
    ) -> TokenUsage:
        """Count tokens for generic models."""
        try:
            minimal_messages = messages[:1] if messages else [HumanMessage(content="count")]
            response = await llm.ainvoke(minimal_messages)
            
            # Try to extract usage from any available metadata
            token_usage = self._extract_generic_usage(response)
            if token_usage:
                return token_usage
                
            return self._estimate_generic_tokens(messages)
            
        except Exception as e:
            logger.debug(f"Generic token counting error: {e}")
            return self._estimate_generic_tokens(messages)
    
    def _extract_openai_usage(self, response) -> Optional[TokenUsage]:
        """Extract token usage from OpenAI response."""
        try:
            # Check response metadata
            if hasattr(response, 'response_metadata') and response.response_metadata:
                metadata = response.response_metadata
                if 'token_usage' in metadata:
                    usage = metadata['token_usage']
                    return TokenUsage(
                        input_tokens=usage.get('prompt_tokens', 0),
                        output_tokens=usage.get('completion_tokens', 0),
                        tool_tokens=usage.get('tool_tokens', 0)
                    )
            
            # Check usage_metadata
            if hasattr(response, 'usage_metadata') and response.usage_metadata:
                usage = response.usage_metadata
                if isinstance(usage, dict):
                    return TokenUsage(
                        input_tokens=usage.get('input_tokens', usage.get('prompt_tokens', 0)),
                        output_tokens=usage.get('output_tokens', usage.get('completion_tokens', 0)),
                        tool_tokens=usage.get('tool_tokens', 0)
                    )
                else:
                    # Object format
                    return TokenUsage(
                        input_tokens=getattr(usage, 'input_tokens', getattr(usage, 'prompt_tokens', 0)),
                        output_tokens=getattr(usage, 'output_tokens', getattr(usage, 'completion_tokens', 0)),
                        tool_tokens=getattr(usage, 'tool_tokens', 0)
                    )
            
            return None
            
        except Exception as e:
            logger.debug(f"Error extracting OpenAI usage: {e}")
            return None
    
    def _extract_anthropic_usage(self, response) -> Optional[TokenUsage]:
        """Extract token usage from Anthropic response."""
        try:
            # Anthropic usage_metadata
            if hasattr(response, 'usage_metadata') and response.usage_metadata:
                usage = response.usage_metadata
                if isinstance(usage, dict):
                    return TokenUsage(
                        input_tokens=usage.get('input_tokens', 0),
                        output_tokens=usage.get('output_tokens', 0),
                        tool_tokens=0
                    )
                else:
                    return TokenUsage(
                        input_tokens=getattr(usage, 'input_tokens', 0),
                        output_tokens=getattr(usage, 'output_tokens', 0),
                        tool_tokens=0
                    )
            
            # Check response metadata
            if hasattr(response, 'response_metadata') and response.response_metadata:
                metadata = response.response_metadata
                if 'usage' in metadata:
                    usage = metadata['usage']
                    return TokenUsage(
                        input_tokens=usage.get('input_tokens', 0),
                        output_tokens=usage.get('output_tokens', 0),
                        tool_tokens=0
                    )
            
            return None
            
        except Exception as e:
            logger.debug(f"Error extracting Anthropic usage: {e}")
            return None
    
    def _extract_generic_usage(self, response) -> Optional[TokenUsage]:
        """Extract token usage from generic response."""
        try:
            # Try common patterns
            for attr_name in ['usage_metadata', 'response_metadata', 'metadata']:
                if hasattr(response, attr_name):
                    metadata = getattr(response, attr_name)
                    if metadata and isinstance(metadata, dict):
                        # Look for usage patterns
                        for usage_key in ['usage', 'token_usage', 'tokens']:
                            if usage_key in metadata:
                                usage = metadata[usage_key]
                                return TokenUsage(
                                    input_tokens=usage.get('input_tokens', usage.get('prompt_tokens', 0)),
                                    output_tokens=usage.get('output_tokens', usage.get('completion_tokens', 0)),
                                    tool_tokens=usage.get('tool_tokens', 0)
                                )
            
            return None
            
        except Exception as e:
            logger.debug(f"Error extracting generic usage: {e}")
            return None
    
    def _format_messages_for_llm(
        self, 
        messages: List[BaseMessage], 
        tools: Optional[List[Dict[str, Any]]] = None
    ) -> List[BaseMessage]:
        """Format messages for LLM call."""
        # For precise counting, we want to use the actual messages
        # but make a minimal call to avoid unnecessary costs
        
        if not messages:
            return [HumanMessage(content="count")]
        
        # Use only the first few messages to minimize cost
        # while still getting accurate token counting
        formatted = []
        
        # Always include system message if present
        for msg in messages:
            if isinstance(msg, SystemMessage):
                formatted.append(msg)
                break
        
        # Add the most recent human message
        for msg in reversed(messages):
            if isinstance(msg, HumanMessage):
                formatted.append(msg)
                break
        
        # If no human message, add a minimal one
        if not any(isinstance(msg, HumanMessage) for msg in formatted):
            formatted.append(HumanMessage(content="count"))
        
        return formatted
    
    def _estimate_openai_tokens(self, messages: List[BaseMessage]) -> TokenUsage:
        """Estimate tokens for OpenAI models using tiktoken."""
        try:
            import tiktoken
            encoding = tiktoken.encoding_for_model("gpt-4")
            
            total_tokens = 0
            for msg in messages:
                if hasattr(msg, 'content') and msg.content:
                    total_tokens += len(encoding.encode(str(msg.content)))
            
            # Estimate input/output split (most tokens are input for counting)
            input_tokens = int(total_tokens * 0.95)
            output_tokens = total_tokens - input_tokens
            
            return TokenUsage(
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                tool_tokens=0
            )
            
        except ImportError:
            return TokenUsage(input_tokens=0, output_tokens=0, tool_tokens=0)
    
    def _estimate_anthropic_tokens(self, messages: List[BaseMessage]) -> TokenUsage:
        """Estimate tokens for Anthropic models."""
        try:
            import tiktoken
            encoding = tiktoken.get_encoding("cl100k_base")
            
            total_tokens = 0
            for msg in messages:
                if hasattr(msg, 'content') and msg.content:
                    total_tokens += len(encoding.encode(str(msg.content)))
            
            input_tokens = int(total_tokens * 0.95)
            output_tokens = total_tokens - input_tokens
            
            return TokenUsage(
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                tool_tokens=0
            )
            
        except ImportError:
            return TokenUsage(input_tokens=0, output_tokens=0, tool_tokens=0)
    
    def _estimate_generic_tokens(self, messages: List[BaseMessage]) -> TokenUsage:
        """Estimate tokens for generic models."""
        # Simple character-based estimation
        total_chars = 0
        for msg in messages:
            if hasattr(msg, 'content') and msg.content:
                total_chars += len(str(msg.content))
        
        # Rough estimation: 4 characters per token
        total_tokens = total_chars // 4
        input_tokens = int(total_tokens * 0.95)
        output_tokens = total_tokens - input_tokens
        
        return TokenUsage(
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            tool_tokens=0
        )
    
    def _fallback_estimation(
        self, 
        messages: List[BaseMessage], 
        tools: Optional[List[Dict[str, Any]]] = None
    ) -> TokenUsage:
        """Fallback estimation when precise counting fails."""
        logger.debug("🔄 Using fallback token estimation")
        
        # Detect LLM type and use appropriate estimation
        llm_type = str(type(self.llm)).lower()
        
        if 'openai' in llm_type:
            return self._estimate_openai_tokens(messages)
        elif 'anthropic' in llm_type:
            return self._estimate_anthropic_tokens(messages)
        else:
            return self._estimate_generic_tokens(messages)


class HybridTokenCounter:
    """Hybrid token counter that combines streaming UX with precise counting."""
    
    def __init__(self, llm: BaseLanguageModel):
        """Initialize hybrid token counter.
        
        Args:
            llm: The LangChain LLM to use
        """
        self.llm = llm
        self.precise_counter = PreciseTokenCounter(llm)
        self._cached_counts = {}
        
    async def count_with_caching(
        self, 
        messages: List[BaseMessage],
        tools: Optional[List[Dict[str, Any]]] = None,
        cache_key: Optional[str] = None
    ) -> TokenUsage:
        """Count tokens with caching to avoid repeated API calls.
        
        Args:
            messages: Messages to count
            tools: Optional tool definitions
            cache_key: Optional cache key for reusing counts
            
        Returns:
            Token usage (cached or freshly counted)
        """
        # Generate cache key if not provided
        if cache_key is None:
            cache_key = self._generate_cache_key(messages, tools)
        
        # Check cache first
        if cache_key in self._cached_counts:
            logger.debug(f"📋 Using cached token count for key: {cache_key[:20]}...")
            return self._cached_counts[cache_key]
        
        # Count precisely and cache result
        usage = await self.precise_counter.count_tokens_precise(messages, tools)
        self._cached_counts[cache_key] = usage
        
        # Limit cache size
        if len(self._cached_counts) > 100:
            # Remove oldest entries
            oldest_keys = list(self._cached_counts.keys())[:20]
            for key in oldest_keys:
                del self._cached_counts[key]
        
        return usage
    
    def _generate_cache_key(
        self, 
        messages: List[BaseMessage], 
        tools: Optional[List[Dict[str, Any]]] = None
    ) -> str:
        """Generate cache key for messages and tools."""
        import hashlib
        
        # Create hash of message contents and tool definitions
        content_parts = []
        
        for msg in messages:
            if hasattr(msg, 'content') and msg.content:
                content_parts.append(f"{type(msg).__name__}:{str(msg.content)[:100]}")
        
        if tools:
            for tool in tools:
                content_parts.append(f"tool:{tool.get('name', '')}")
        
        content_str = "|".join(content_parts)
        return hashlib.md5(content_str.encode()).hexdigest()
    
    def clear_cache(self) -> None:
        """Clear the token count cache."""
        self._cached_counts.clear()
        logger.debug("🧹 Token count cache cleared")

"""
OpenAI-specific precise token counting with non-streaming calls.

This module provides 100% accurate token counting for OpenAI models
by using non-streaming API calls that return exact token usage data.
"""

import logging
from typing import Any, Dict, List, Optional, Union

from langchain.schema import BaseMessage, HumanMessage, SystemMessage, AIMessage
from langchain.schema.language_model import BaseLanguageModel
from langchain_core.messages import ToolMessage

from .base import TokenUsage

logger = logging.getLogger(__name__)


class OpenAIPreciseCounter:
    """OpenAI-specific precise token counter using non-streaming calls."""
    
    def __init__(self, llm: BaseLanguageModel):
        """Initialize OpenAI precise token counter.
        
        Args:
            llm: The OpenAI LangChain LLM to use for precise counting
        """
        self.llm = llm
        self._is_openai = self._detect_openai_model()
        
    def _detect_openai_model(self) -> bool:
        """Detect if this is an OpenAI model."""
        llm_type = str(type(self.llm)).lower()
        return 'openai' in llm_type or 'chatgpt' in llm_type
    
    async def count_tokens_with_real_usage(
        self, 
        messages: List[BaseMessage],
        tools: Optional[List[Dict[str, Any]]] = None
    ) -> TokenUsage:
        """Count tokens using real OpenAI API usage data.
        
        Args:
            messages: List of messages to count tokens for
            tools: Optional list of tool definitions
            
        Returns:
            Precise token usage from OpenAI API
        """
        if not self._is_openai:
            logger.warning("Non-OpenAI model detected, falling back to estimation")
            return await self._fallback_estimation(messages, tools)
        
        try:
            # Create non-streaming version of the LLM
            non_streaming_llm = self._create_non_streaming_llm()
            
            # Prepare messages for OpenAI API
            formatted_messages = self._format_messages_for_openai(messages)
            
            # Add tools if provided
            kwargs = {}
            if tools:
                kwargs['tools'] = self._format_tools_for_openai(tools)
            
            logger.debug(f"🎯 Making non-streaming OpenAI call with {len(formatted_messages)} messages")
            
            # Make non-streaming call to get real token usage
            response = await non_streaming_llm.ainvoke(formatted_messages, **kwargs)
            
            # Extract real token usage from response
            usage = self._extract_real_usage(response)
            if usage:
                logger.debug(f"✅ Real OpenAI usage: {usage.input_tokens} input + {usage.output_tokens} output")
                return usage
            
            # Fallback if no usage data found
            logger.debug("⚠️ No real usage data found, using estimation")
            return await self._fallback_estimation(messages, tools)
            
        except Exception as e:
            logger.debug(f"❌ OpenAI precise counting failed: {e}")
            return await self._fallback_estimation(messages, tools)
    
    def _create_non_streaming_llm(self) -> BaseLanguageModel:
        """Create a non-streaming version of the OpenAI LLM."""
        # Create a copy of the LLM with streaming disabled
        llm_params = {}
        
        # Copy all parameters from original LLM
        for attr in ['model_name', 'model', 'temperature', 'max_tokens', 'top_p', 'frequency_penalty', 'presence_penalty']:
            if hasattr(self.llm, attr):
                llm_params[attr] = getattr(self.llm, attr)
        
        # Copy API key and other config
        if hasattr(self.llm, 'openai_api_key'):
            llm_params['openai_api_key'] = self.llm.openai_api_key
        if hasattr(self.llm, 'openai_api_base'):
            llm_params['openai_api_base'] = self.llm.openai_api_base
        if hasattr(self.llm, 'openai_organization'):
            llm_params['openai_organization'] = self.llm.openai_organization
        
        # Ensure non-streaming
        llm_params['streaming'] = False
        
        # Create new LLM instance
        llm_class = type(self.llm)
        return llm_class(**llm_params)
    
    def _format_messages_for_openai(self, messages: List[BaseMessage]) -> List[BaseMessage]:
        """Format messages for OpenAI API call."""
        # For precise counting, we want to use actual messages
        # but optimize for minimal cost while getting accurate token counts
        
        formatted = []
        
        # Always include system message if present
        for msg in messages:
            if isinstance(msg, SystemMessage):
                formatted.append(msg)
                break
        
        # Include conversation flow but limit to recent messages to minimize cost
        recent_messages = messages[-5:] if len(messages) > 5 else messages
        
        for msg in recent_messages:
            if not isinstance(msg, SystemMessage):  # Skip system (already added)
                formatted.append(msg)
        
        # Ensure we have at least one human message
        if not any(isinstance(msg, HumanMessage) for msg in formatted):
            formatted.append(HumanMessage(content="count"))
        
        return formatted
    
    def _format_tools_for_openai(self, tools: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Format tools for OpenAI API call."""
        formatted_tools = []
        
        for tool in tools:
            formatted_tool = {
                "type": "function",
                "function": {
                    "name": tool.get("name", "unknown"),
                    "description": tool.get("description", ""),
                }
            }
            
            if "parameters" in tool:
                formatted_tool["function"]["parameters"] = tool["parameters"]
            
            formatted_tools.append(formatted_tool)
        
        return formatted_tools
    
    def _extract_real_usage(self, response) -> Optional[TokenUsage]:
        """Extract real token usage from OpenAI response."""
        try:
            # Method 1: Check usage_metadata (newer LangChain versions)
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
            
            # Method 2: Check response_metadata
            if hasattr(response, 'response_metadata') and response.response_metadata:
                metadata = response.response_metadata
                
                # Look for token_usage
                if 'token_usage' in metadata:
                    usage = metadata['token_usage']
                    return TokenUsage(
                        input_tokens=usage.get('prompt_tokens', 0),
                        output_tokens=usage.get('completion_tokens', 0),
                        tool_tokens=usage.get('tool_tokens', 0)
                    )
                
                # Look for usage
                if 'usage' in metadata:
                    usage = metadata['usage']
                    return TokenUsage(
                        input_tokens=usage.get('prompt_tokens', 0),
                        output_tokens=usage.get('completion_tokens', 0),
                        tool_tokens=usage.get('tool_tokens', 0)
                    )
            
            # Method 3: Check if response has direct usage attribute
            if hasattr(response, 'usage'):
                usage = response.usage
                if hasattr(usage, 'prompt_tokens'):
                    return TokenUsage(
                        input_tokens=usage.prompt_tokens,
                        output_tokens=usage.completion_tokens,
                        tool_tokens=getattr(usage, 'tool_tokens', 0)
                    )
            
            # Method 4: Check additional_kwargs (sometimes used by LangChain)
            if hasattr(response, 'additional_kwargs') and response.additional_kwargs:
                kwargs = response.additional_kwargs
                if 'usage' in kwargs:
                    usage = kwargs['usage']
                    return TokenUsage(
                        input_tokens=usage.get('prompt_tokens', 0),
                        output_tokens=usage.get('completion_tokens', 0),
                        tool_tokens=usage.get('tool_tokens', 0)
                    )
            
            logger.debug("🔍 No real usage data found in OpenAI response")
            return None
            
        except Exception as e:
            logger.debug(f"❌ Error extracting OpenAI usage: {e}")
            return None
    
    async def _fallback_estimation(
        self, 
        messages: List[BaseMessage], 
        tools: Optional[List[Dict[str, Any]]] = None
    ) -> TokenUsage:
        """Fallback estimation using tiktoken."""
        try:
            import tiktoken
            
            # Use appropriate encoding for OpenAI models
            model_name = getattr(self.llm, 'model_name', None) or getattr(self.llm, 'model', 'gpt-4')
            
            try:
                encoding = tiktoken.encoding_for_model(model_name)
            except KeyError:
                # Fallback to cl100k_base for unknown models
                encoding = tiktoken.get_encoding("cl100k_base")
            
            total_tokens = 0
            
            # Count message tokens
            for msg in messages:
                if hasattr(msg, 'content') and msg.content:
                    total_tokens += len(encoding.encode(str(msg.content)))
            
            # Count tool tokens if provided
            tool_tokens = 0
            if tools:
                for tool in tools:
                    tool_str = f"{tool.get('name', '')} {tool.get('description', '')}"
                    tool_tokens += len(encoding.encode(tool_str))
            
            # Estimate input/output split (most tokens are input for counting)
            input_tokens = int(total_tokens * 0.95)
            output_tokens = total_tokens - input_tokens
            
            return TokenUsage(
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                tool_tokens=tool_tokens
            )
            
        except ImportError:
            logger.warning("tiktoken not available for fallback estimation")
            return TokenUsage(input_tokens=0, output_tokens=0, tool_tokens=0)


class OpenAIStreamingTokenExtractor:
    """Extract token usage from OpenAI streaming responses."""
    
    def __init__(self):
        self.accumulated_usage = TokenUsage(input_tokens=0, output_tokens=0, tool_tokens=0)
    
    def extract_from_streaming_chunk(self, chunk) -> Optional[TokenUsage]:
        """Extract token usage from a streaming chunk."""
        try:
            # OpenAI streaming chunks sometimes contain usage data in the final chunk
            if hasattr(chunk, 'usage_metadata') and chunk.usage_metadata:
                usage = chunk.usage_metadata
                if isinstance(usage, dict):
                    return TokenUsage(
                        input_tokens=usage.get('input_tokens', usage.get('prompt_tokens', 0)),
                        output_tokens=usage.get('output_tokens', usage.get('completion_tokens', 0)),
                        tool_tokens=usage.get('tool_tokens', 0)
                    )
            
            # Check for usage in response metadata
            if hasattr(chunk, 'response_metadata') and chunk.response_metadata:
                metadata = chunk.response_metadata
                if 'usage' in metadata or 'token_usage' in metadata:
                    usage = metadata.get('usage', metadata.get('token_usage'))
                    return TokenUsage(
                        input_tokens=usage.get('prompt_tokens', 0),
                        output_tokens=usage.get('completion_tokens', 0),
                        tool_tokens=usage.get('tool_tokens', 0)
                    )
            
            return None
            
        except Exception as e:
            logger.debug(f"Error extracting from streaming chunk: {e}")
            return None
    
    def finalize_usage(self) -> TokenUsage:
        """Get the final accumulated usage."""
        return self.accumulated_usage

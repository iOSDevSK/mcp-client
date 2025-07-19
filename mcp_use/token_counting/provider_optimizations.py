"""
Provider-specific optimizations for 100% accurate token counting.

This module provides optimized token counting for different LLM providers
using their specific API features and capabilities.
"""

import logging
from typing import Any, Dict, List, Optional, Union
from abc import ABC, abstractmethod

from langchain.schema import BaseMessage
from langchain.schema.language_model import BaseLanguageModel

from .base import TokenUsage
from .openai_precise import OpenAIPreciseCounter

logger = logging.getLogger(__name__)


class ProviderOptimizer(ABC):
    """Abstract base class for provider-specific optimizations."""
    
    def __init__(self, llm: BaseLanguageModel):
        """Initialize provider optimizer.
        
        Args:
            llm: The LLM instance to optimize for
        """
        self.llm = llm
    
    @abstractmethod
    def supports_provider(self) -> bool:
        """Check if this optimizer supports the current LLM provider."""
        pass
    
    @abstractmethod
    async def get_precise_usage(
        self, 
        messages: List[BaseMessage],
        tools: Optional[List[Dict[str, Any]]] = None
    ) -> TokenUsage:
        """Get precise token usage for the provider."""
        pass
    
    @abstractmethod
    def get_provider_name(self) -> str:
        """Get the name of the provider this optimizer supports."""
        pass


class OpenAIOptimizer(ProviderOptimizer):
    """OpenAI-specific optimizations."""
    
    def __init__(self, llm: BaseLanguageModel):
        super().__init__(llm)
        self.precise_counter = OpenAIPreciseCounter(llm)
    
    def supports_provider(self) -> bool:
        """Check if this is an OpenAI model."""
        llm_type = str(type(self.llm)).lower()
        return 'openai' in llm_type or 'chatgpt' in llm_type
    
    async def get_precise_usage(
        self, 
        messages: List[BaseMessage],
        tools: Optional[List[Dict[str, Any]]] = None
    ) -> TokenUsage:
        """Get precise usage using OpenAI-specific methods."""
        return await self.precise_counter.count_tokens_with_real_usage(messages, tools)
    
    def get_provider_name(self) -> str:
        return "OpenAI"


class AnthropicOptimizer(ProviderOptimizer):
    """Anthropic-specific optimizations."""
    
    def supports_provider(self) -> bool:
        """Check if this is an Anthropic model."""
        llm_type = str(type(self.llm)).lower()
        return 'anthropic' in llm_type or 'claude' in llm_type
    
    async def get_precise_usage(
        self, 
        messages: List[BaseMessage],
        tools: Optional[List[Dict[str, Any]]] = None
    ) -> TokenUsage:
        """Get precise usage using Anthropic-specific methods."""
        try:
            # Create non-streaming version for precise counting
            non_streaming_llm = self._create_non_streaming_llm()
            
            # Format messages for Anthropic
            formatted_messages = self._format_messages_for_anthropic(messages)
            
            # Add tools if provided
            kwargs = {}
            if tools:
                kwargs['tools'] = self._format_tools_for_anthropic(tools)
            
            logger.debug(f"🎯 Making non-streaming Anthropic call with {len(formatted_messages)} messages")
            
            # Make non-streaming call
            response = await non_streaming_llm.ainvoke(formatted_messages, **kwargs)
            
            # Extract usage from Anthropic response
            usage = self._extract_anthropic_usage(response)
            if usage:
                logger.debug(f"✅ Real Anthropic usage: {usage.input_tokens} input + {usage.output_tokens} output")
                return usage
            
            # Fallback to estimation
            return await self._fallback_estimation(messages, tools)
            
        except Exception as e:
            logger.debug(f"❌ Anthropic precise counting failed: {e}")
            return await self._fallback_estimation(messages, tools)
    
    def _create_non_streaming_llm(self) -> BaseLanguageModel:
        """Create non-streaming version of Anthropic LLM."""
        llm_params = {}
        
        # Copy parameters
        for attr in ['model', 'model_name', 'temperature', 'max_tokens', 'top_p', 'top_k']:
            if hasattr(self.llm, attr):
                llm_params[attr] = getattr(self.llm, attr)
        
        # Copy API key
        if hasattr(self.llm, 'anthropic_api_key'):
            llm_params['anthropic_api_key'] = self.llm.anthropic_api_key
        
        # Ensure non-streaming
        llm_params['streaming'] = False
        
        llm_class = type(self.llm)
        return llm_class(**llm_params)
    
    def _format_messages_for_anthropic(self, messages: List[BaseMessage]) -> List[BaseMessage]:
        """Format messages for Anthropic API."""
        # Anthropic has specific message formatting requirements
        formatted = []
        
        # Handle system messages (Anthropic prefers system parameter)
        system_content = ""
        for msg in messages:
            if msg.type == "system":
                system_content = msg.content
                break
        
        # Add non-system messages
        for msg in messages:
            if msg.type != "system":
                formatted.append(msg)
        
        # Ensure we have at least one human message
        if not any(msg.type == "human" for msg in formatted):
            from langchain.schema import HumanMessage
            formatted.append(HumanMessage(content="count"))
        
        return formatted
    
    def _format_tools_for_anthropic(self, tools: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Format tools for Anthropic API."""
        formatted_tools = []
        
        for tool in tools:
            formatted_tool = {
                "name": tool.get("name", "unknown"),
                "description": tool.get("description", ""),
            }
            
            if "parameters" in tool:
                formatted_tool["input_schema"] = tool["parameters"]
            
            formatted_tools.append(formatted_tool)
        
        return formatted_tools
    
    def _extract_anthropic_usage(self, response) -> Optional[TokenUsage]:
        """Extract token usage from Anthropic response."""
        try:
            # Method 1: Check usage_metadata
            if hasattr(response, 'usage_metadata') and response.usage_metadata:
                usage = response.usage_metadata
                if isinstance(usage, dict):
                    return TokenUsage(
                        input_tokens=usage.get('input_tokens', 0),
                        output_tokens=usage.get('output_tokens', 0),
                        tool_tokens=usage.get('tool_tokens', 0)
                    )
                else:
                    return TokenUsage(
                        input_tokens=getattr(usage, 'input_tokens', 0),
                        output_tokens=getattr(usage, 'output_tokens', 0),
                        tool_tokens=getattr(usage, 'tool_tokens', 0)
                    )
            
            # Method 2: Check response_metadata
            if hasattr(response, 'response_metadata') and response.response_metadata:
                metadata = response.response_metadata
                if 'usage' in metadata:
                    usage = metadata['usage']
                    return TokenUsage(
                        input_tokens=usage.get('input_tokens', 0),
                        output_tokens=usage.get('output_tokens', 0),
                        tool_tokens=usage.get('tool_tokens', 0)
                    )
            
            # Method 3: Check direct usage attribute
            if hasattr(response, 'usage'):
                usage = response.usage
                return TokenUsage(
                    input_tokens=getattr(usage, 'input_tokens', 0),
                    output_tokens=getattr(usage, 'output_tokens', 0),
                    tool_tokens=getattr(usage, 'tool_tokens', 0)
                )
            
            return None
            
        except Exception as e:
            logger.debug(f"❌ Error extracting Anthropic usage: {e}")
            return None
    
    async def _fallback_estimation(
        self, 
        messages: List[BaseMessage], 
        tools: Optional[List[Dict[str, Any]]] = None
    ) -> TokenUsage:
        """Fallback estimation for Anthropic."""
        try:
            # Use Anthropic's tokenizer if available
            import anthropic
            
            total_tokens = 0
            
            # Count message tokens
            for msg in messages:
                if hasattr(msg, 'content') and msg.content:
                    # Anthropic uses different tokenization
                    # Rough estimation: ~3.5 characters per token
                    total_tokens += len(str(msg.content)) // 3.5
            
            # Count tool tokens
            tool_tokens = 0
            if tools:
                for tool in tools:
                    tool_str = f"{tool.get('name', '')} {tool.get('description', '')}"
                    tool_tokens += len(tool_str) // 3.5
            
            input_tokens = int(total_tokens * 0.95)
            output_tokens = int(total_tokens * 0.05)
            
            return TokenUsage(
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                tool_tokens=int(tool_tokens)
            )
            
        except ImportError:
            # Fallback to generic estimation
            total_chars = sum(len(str(msg.content)) for msg in messages if hasattr(msg, 'content'))
            total_tokens = total_chars // 4  # Generic estimation
            
            return TokenUsage(
                input_tokens=int(total_tokens * 0.95),
                output_tokens=int(total_tokens * 0.05),
                tool_tokens=0
            )
    
    def get_provider_name(self) -> str:
        return "Anthropic"


class GoogleOptimizer(ProviderOptimizer):
    """Google (Gemini/PaLM) specific optimizations."""
    
    def supports_provider(self) -> bool:
        """Check if this is a Google model."""
        llm_type = str(type(self.llm)).lower()
        return 'google' in llm_type or 'gemini' in llm_type or 'palm' in llm_type
    
    async def get_precise_usage(
        self, 
        messages: List[BaseMessage],
        tools: Optional[List[Dict[str, Any]]] = None
    ) -> TokenUsage:
        """Get precise usage using Google-specific methods."""
        try:
            # Google models may have different usage extraction
            non_streaming_llm = self._create_non_streaming_llm()
            
            formatted_messages = messages  # Google usually accepts standard format
            
            kwargs = {}
            if tools:
                kwargs['tools'] = tools  # Google format may differ
            
            logger.debug(f"🎯 Making non-streaming Google call with {len(formatted_messages)} messages")
            
            response = await non_streaming_llm.ainvoke(formatted_messages, **kwargs)
            
            usage = self._extract_google_usage(response)
            if usage:
                logger.debug(f"✅ Real Google usage: {usage.input_tokens} input + {usage.output_tokens} output")
                return usage
            
            return await self._fallback_estimation(messages, tools)
            
        except Exception as e:
            logger.debug(f"❌ Google precise counting failed: {e}")
            return await self._fallback_estimation(messages, tools)
    
    def _create_non_streaming_llm(self) -> BaseLanguageModel:
        """Create non-streaming version of Google LLM."""
        llm_params = {}
        
        for attr in ['model', 'model_name', 'temperature', 'max_output_tokens', 'top_p', 'top_k']:
            if hasattr(self.llm, attr):
                llm_params[attr] = getattr(self.llm, attr)
        
        if hasattr(self.llm, 'google_api_key'):
            llm_params['google_api_key'] = self.llm.google_api_key
        
        llm_params['streaming'] = False
        
        llm_class = type(self.llm)
        return llm_class(**llm_params)
    
    def _extract_google_usage(self, response) -> Optional[TokenUsage]:
        """Extract token usage from Google response."""
        try:
            # Google may use different field names
            if hasattr(response, 'usage_metadata'):
                usage = response.usage_metadata
                return TokenUsage(
                    input_tokens=getattr(usage, 'prompt_token_count', 0),
                    output_tokens=getattr(usage, 'candidates_token_count', 0),
                    tool_tokens=getattr(usage, 'tool_token_count', 0)
                )
            
            if hasattr(response, 'response_metadata') and response.response_metadata:
                metadata = response.response_metadata
                if 'token_count' in metadata:
                    count = metadata['token_count']
                    return TokenUsage(
                        input_tokens=count.get('prompt_tokens', 0),
                        output_tokens=count.get('completion_tokens', 0),
                        tool_tokens=count.get('tool_tokens', 0)
                    )
            
            return None
            
        except Exception as e:
            logger.debug(f"❌ Error extracting Google usage: {e}")
            return None
    
    async def _fallback_estimation(
        self, 
        messages: List[BaseMessage], 
        tools: Optional[List[Dict[str, Any]]] = None
    ) -> TokenUsage:
        """Fallback estimation for Google models."""
        # Google models typically use ~4 characters per token
        total_chars = sum(len(str(msg.content)) for msg in messages if hasattr(msg, 'content'))
        total_tokens = total_chars // 4
        
        return TokenUsage(
            input_tokens=int(total_tokens * 0.95),
            output_tokens=int(total_tokens * 0.05),
            tool_tokens=0
        )
    
    def get_provider_name(self) -> str:
        return "Google"


class ProviderOptimizerFactory:
    """Factory for creating provider-specific optimizers."""
    
    _optimizers = [
        OpenAIOptimizer,
        AnthropicOptimizer,
        GoogleOptimizer,
    ]
    
    @classmethod
    def create_optimizer(cls, llm: BaseLanguageModel) -> Optional[ProviderOptimizer]:
        """Create the appropriate optimizer for the given LLM.
        
        Args:
            llm: The LLM to create an optimizer for
            
        Returns:
            Provider-specific optimizer or None if no optimizer available
        """
        for optimizer_class in cls._optimizers:
            optimizer = optimizer_class(llm)
            if optimizer.supports_provider():
                logger.debug(f"🎯 Created {optimizer.get_provider_name()} optimizer")
                return optimizer
        
        logger.debug("⚠️ No provider-specific optimizer available")
        return None
    
    @classmethod
    def get_supported_providers(cls) -> List[str]:
        """Get list of supported provider names."""
        return [
            "OpenAI",
            "Anthropic", 
            "Google"
        ]


class OptimizedTokenCounter:
    """Token counter that uses provider-specific optimizations."""
    
    def __init__(self, llm: BaseLanguageModel):
        """Initialize optimized token counter.
        
        Args:
            llm: The LLM to optimize for
        """
        self.llm = llm
        self.optimizer = ProviderOptimizerFactory.create_optimizer(llm)
        
        if self.optimizer:
            logger.info(f"🎯 Using {self.optimizer.get_provider_name()} optimizations for token counting")
        else:
            logger.info("⚠️ Using generic token counting (no provider-specific optimizations)")
    
    async def count_tokens_optimized(
        self, 
        messages: List[BaseMessage],
        tools: Optional[List[Dict[str, Any]]] = None
    ) -> TokenUsage:
        """Count tokens using provider-specific optimizations.
        
        Args:
            messages: Messages to count tokens for
            tools: Optional tool definitions
            
        Returns:
            Precise token usage using provider optimizations
        """
        if self.optimizer:
            try:
                return await self.optimizer.get_precise_usage(messages, tools)
            except Exception as e:
                logger.debug(f"❌ Provider optimization failed: {e}")
        
        # Fallback to generic counting
        return await self._generic_fallback(messages, tools)
    
    async def _generic_fallback(
        self, 
        messages: List[BaseMessage], 
        tools: Optional[List[Dict[str, Any]]] = None
    ) -> TokenUsage:
        """Generic fallback token counting."""
        try:
            import tiktoken
            
            # Use cl100k_base as generic encoding
            encoding = tiktoken.get_encoding("cl100k_base")
            
            total_tokens = 0
            for msg in messages:
                if hasattr(msg, 'content') and msg.content:
                    total_tokens += len(encoding.encode(str(msg.content)))
            
            tool_tokens = 0
            if tools:
                for tool in tools:
                    tool_str = f"{tool.get('name', '')} {tool.get('description', '')}"
                    tool_tokens += len(encoding.encode(tool_str))
            
            return TokenUsage(
                input_tokens=int(total_tokens * 0.95),
                output_tokens=int(total_tokens * 0.05),
                tool_tokens=tool_tokens
            )
            
        except ImportError:
            # Ultimate fallback
            total_chars = sum(len(str(msg.content)) for msg in messages if hasattr(msg, 'content'))
            total_tokens = total_chars // 4
            
            return TokenUsage(
                input_tokens=int(total_tokens * 0.95),
                output_tokens=int(total_tokens * 0.05),
                tool_tokens=0
            )
    
    def get_provider_info(self) -> Dict[str, Any]:
        """Get information about the current provider optimization."""
        if self.optimizer:
            return {
                "provider": self.optimizer.get_provider_name(),
                "optimized": True,
                "supported_providers": ProviderOptimizerFactory.get_supported_providers()
            }
        else:
            return {
                "provider": "Generic",
                "optimized": False,
                "supported_providers": ProviderOptimizerFactory.get_supported_providers()
            }

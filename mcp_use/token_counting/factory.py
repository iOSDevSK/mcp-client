"""Factory for creating token counters based on model type."""

import re
from typing import Optional

from .base import BaseTokenCounter
from .providers import AnthropicTokenCounter, DefaultTokenCounter, OpenAITokenCounter


class TokenCounterFactory:
    """Factory for creating appropriate token counters."""
    
    @staticmethod
    def create_counter(model_name: Optional[str] = None) -> BaseTokenCounter:
        """Create a token counter based on the model name.
        
        Args:
            model_name: Name of the model
            
        Returns:
            Appropriate token counter instance
        """
        if not model_name:
            return DefaultTokenCounter()
        
        model_name_lower = model_name.lower()
        
        # Anthropic models
        if any(name in model_name_lower for name in ['claude', 'anthropic']):
            return AnthropicTokenCounter(model_name)
        
        # OpenAI models
        if any(name in model_name_lower for name in ['gpt', 'openai', 'o1']):
            return OpenAITokenCounter(model_name)
        
        # Other models that might use OpenAI-compatible tokenization
        if any(name in model_name_lower for name in ['llama', 'mistral', 'mixtral']):
            return OpenAITokenCounter(model_name)
        
        # Default fallback
        return DefaultTokenCounter(model_name)


def get_token_counter(model_name: Optional[str] = None) -> BaseTokenCounter:
    """Convenience function to get a token counter.
    
    Args:
        model_name: Name of the model
        
    Returns:
        Appropriate token counter instance
    """
    return TokenCounterFactory.create_counter(model_name)

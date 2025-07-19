"""Token counter implementations for different LLM providers."""

import json
import re
from typing import Any, Dict, List, Optional

from .base import BaseTokenCounter, TokenUsage


class DefaultTokenCounter(BaseTokenCounter):
    """Default token counter using simple heuristics."""
    
    def count_tokens(self, text: str) -> int:
        """Count tokens using simple word-based heuristic.
        
        This is a rough approximation: ~4 characters per token for English text.
        """
        if not text:
            return 0
        
        # Simple approximation: 4 characters per token
        char_count = len(text)
        token_estimate = max(1, char_count // 4)
        
        # Adjust for special tokens and formatting
        # Add tokens for JSON structure, code blocks, etc.
        if '{' in text and '}' in text:
            token_estimate += text.count('{') + text.count('}')
        
        if '```' in text:
            token_estimate += text.count('```') * 2
        
        return token_estimate
    
    def count_message_tokens(self, messages: List[Dict[str, Any]]) -> int:
        """Count tokens in messages."""
        total_tokens = 0
        
        for message in messages:
            # Count role tokens (system, user, assistant, tool)
            total_tokens += 4  # Base tokens per message
            
            # Count content tokens
            content = message.get('content', '')
            if isinstance(content, str):
                total_tokens += self.count_tokens(content)
            elif isinstance(content, list):
                # Handle multimodal content
                for item in content:
                    if isinstance(item, dict) and item.get('type') == 'text':
                        total_tokens += self.count_tokens(item.get('text', ''))
                    elif isinstance(item, dict) and item.get('type') == 'image':
                        # Image tokens (rough estimate)
                        total_tokens += 256
            
            # Count tool call tokens
            if 'tool_calls' in message:
                for tool_call in message['tool_calls']:
                    total_tokens += self.count_tokens(json.dumps(tool_call))
            
            # Count tool result tokens
            if 'tool_call_id' in message:
                total_tokens += 10  # Tool call ID overhead
        
        return total_tokens


class OpenAITokenCounter(BaseTokenCounter):
    """Token counter for OpenAI models."""
    
    def __init__(self, model_name: Optional[str] = None):
        super().__init__(model_name)
        self._tiktoken = None
        self._encoding = None
        self._init_tiktoken()
    
    def _init_tiktoken(self):
        """Initialize tiktoken if available."""
        try:
            import tiktoken
            self._tiktoken = tiktoken
            
            if self.model_name:
                try:
                    self._encoding = tiktoken.encoding_for_model(self.model_name)
                except KeyError:
                    # Fallback to cl100k_base for unknown models
                    self._encoding = tiktoken.get_encoding("cl100k_base")
            else:
                self._encoding = tiktoken.get_encoding("cl100k_base")
        except ImportError:
            # tiktoken not available, fall back to default counting
            self._tiktoken = None
            self._encoding = None
    
    def count_tokens(self, text: str) -> int:
        """Count tokens using tiktoken if available."""
        if not text:
            return 0
        
        if self._encoding:
            try:
                return len(self._encoding.encode(text))
            except Exception:
                # Fallback to default counting
                pass
        
        # Fallback to default implementation
        return super().count_tokens(text)
    
    def count_message_tokens(self, messages: List[Dict[str, Any]]) -> int:
        """Count tokens in messages using OpenAI's token counting logic."""
        if not self._encoding:
            return super().count_message_tokens(messages)
        
        try:
            num_tokens = 0
            
            for message in messages:
                num_tokens += 3  # every message follows <|start|>{role/name}\n{content}<|end|>\n
                
                for key, value in message.items():
                    if key == "content":
                        if isinstance(value, str):
                            num_tokens += len(self._encoding.encode(value))
                        elif isinstance(value, list):
                            # Handle multimodal content
                            for item in value:
                                if isinstance(item, dict) and item.get('type') == 'text':
                                    num_tokens += len(self._encoding.encode(item.get('text', '')))
                                elif isinstance(item, dict) and item.get('type') == 'image':
                                    # GPT-4V image tokens (rough estimate)
                                    num_tokens += 256
                    elif key == "tool_calls":
                        # Count tool call tokens
                        for tool_call in value:
                            num_tokens += len(self._encoding.encode(json.dumps(tool_call)))
                    else:
                        num_tokens += len(self._encoding.encode(str(value)))
            
            num_tokens += 3  # every reply is primed with <|start|>assistant<|message|>
            return num_tokens
            
        except Exception:
            # Fallback to default counting
            return super().count_message_tokens(messages)
    
    def extract_usage_from_response(self, response: Any) -> TokenUsage:
        """Extract token usage from OpenAI response."""
        usage = TokenUsage()
        
        try:
            # Handle different response types
            if hasattr(response, 'usage'):
                openai_usage = response.usage
                usage.input_tokens = getattr(openai_usage, 'prompt_tokens', 0)
                usage.output_tokens = getattr(openai_usage, 'completion_tokens', 0)
                usage.total_tokens = getattr(openai_usage, 'total_tokens', 0)
            elif isinstance(response, dict) and 'usage' in response:
                openai_usage = response['usage']
                usage.input_tokens = openai_usage.get('prompt_tokens', 0)
                usage.output_tokens = openai_usage.get('completion_tokens', 0)
                usage.total_tokens = openai_usage.get('total_tokens', 0)
        except Exception:
            # If extraction fails, return empty usage
            pass
        
        return usage


class AnthropicTokenCounter(BaseTokenCounter):
    """Token counter for Anthropic Claude models."""
    
    def __init__(self, model_name: Optional[str] = None):
        super().__init__(model_name)
        self._anthropic = None
        self._init_anthropic()
    
    def _init_anthropic(self):
        """Initialize Anthropic client if available."""
        try:
            import anthropic
            self._anthropic = anthropic
        except ImportError:
            self._anthropic = None
    
    def count_tokens(self, text: str) -> int:
        """Count tokens using Anthropic's counting if available."""
        if not text:
            return 0
        
        if self._anthropic:
            try:
                # Use Anthropic's token counting if available
                client = self._anthropic.Anthropic()
                response = client.count_tokens(text)
                return response.token_count
            except Exception:
                # Fallback to estimation
                pass
        
        # Claude models use similar tokenization to GPT models
        # Rough approximation: slightly fewer tokens than character count / 4
        char_count = len(text)
        token_estimate = max(1, int(char_count * 0.22))  # ~4.5 chars per token
        
        return token_estimate
    
    def count_message_tokens(self, messages: List[Dict[str, Any]]) -> int:
        """Count tokens in messages for Claude."""
        total_tokens = 0
        
        for message in messages:
            # Claude message overhead
            total_tokens += 3
            
            # Count content tokens
            content = message.get('content', '')
            if isinstance(content, str):
                total_tokens += self.count_tokens(content)
            elif isinstance(content, list):
                for item in content:
                    if isinstance(item, dict) and item.get('type') == 'text':
                        total_tokens += self.count_tokens(item.get('text', ''))
                    elif isinstance(item, dict) and item.get('type') == 'image':
                        # Claude image tokens (estimate)
                        total_tokens += 200
            
            # Count tool use tokens
            if 'tool_calls' in message:
                for tool_call in message['tool_calls']:
                    total_tokens += self.count_tokens(json.dumps(tool_call))
        
        return total_tokens
    
    def extract_usage_from_response(self, response: Any) -> TokenUsage:
        """Extract token usage from Anthropic response."""
        usage = TokenUsage()
        
        try:
            # Handle different response types
            if hasattr(response, 'usage'):
                anthropic_usage = response.usage
                usage.input_tokens = getattr(anthropic_usage, 'input_tokens', 0)
                usage.output_tokens = getattr(anthropic_usage, 'output_tokens', 0)
                usage.cache_tokens = getattr(anthropic_usage, 'cache_creation_input_tokens', 0)
                usage.cache_tokens += getattr(anthropic_usage, 'cache_read_input_tokens', 0)
                usage.total_tokens = usage.input_tokens + usage.output_tokens
            elif isinstance(response, dict) and 'usage' in response:
                anthropic_usage = response['usage']
                usage.input_tokens = anthropic_usage.get('input_tokens', 0)
                usage.output_tokens = anthropic_usage.get('output_tokens', 0)
                usage.cache_tokens = anthropic_usage.get('cache_creation_input_tokens', 0)
                usage.cache_tokens += anthropic_usage.get('cache_read_input_tokens', 0)
                usage.total_tokens = usage.input_tokens + usage.output_tokens
        except Exception:
            # If extraction fails, return empty usage
            pass
        
        return usage

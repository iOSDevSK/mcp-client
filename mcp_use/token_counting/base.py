"""Base classes for token counting."""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Union
from datetime import datetime


@dataclass
class TokenUsage:
    """Represents token usage for a single operation."""
    
    input_tokens: int = 0
    output_tokens: int = 0
    tool_tokens: int = 0
    cache_tokens: int = 0
    total_tokens: int = 0
    
    def __post_init__(self):
        """Calculate total tokens if not provided."""
        if self.total_tokens == 0:
            self.total_tokens = self.input_tokens + self.output_tokens + self.tool_tokens
    
    def add(self, other: "TokenUsage") -> "TokenUsage":
        """Add another TokenUsage to this one."""
        return TokenUsage(
            input_tokens=self.input_tokens + other.input_tokens,
            output_tokens=self.output_tokens + other.output_tokens,
            tool_tokens=self.tool_tokens + other.tool_tokens,
            cache_tokens=self.cache_tokens + other.cache_tokens,
            total_tokens=self.total_tokens + other.total_tokens,
        )
    
    def to_dict(self) -> Dict[str, int]:
        """Convert to dictionary."""
        return {
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "tool_tokens": self.tool_tokens,
            "cache_tokens": self.cache_tokens,
            "total_tokens": self.total_tokens,
        }


@dataclass
class TokenUsageSnapshot:
    """Represents a snapshot of token usage at a point in time."""
    
    timestamp: datetime = field(default_factory=datetime.now)
    session_id: Optional[str] = None
    agent_id: Optional[str] = None
    operation: Optional[str] = None
    usage: TokenUsage = field(default_factory=TokenUsage)
    cumulative_usage: TokenUsage = field(default_factory=TokenUsage)
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "timestamp": self.timestamp.isoformat(),
            "session_id": self.session_id,
            "agent_id": self.agent_id,
            "operation": self.operation,
            "usage": self.usage.to_dict(),
            "cumulative_usage": self.cumulative_usage.to_dict(),
            "metadata": self.metadata,
        }


class BaseTokenCounter(ABC):
    """Base class for token counting implementations."""
    
    def __init__(self, model_name: Optional[str] = None):
        """Initialize token counter.
        
        Args:
            model_name: Name of the model for accurate counting
        """
        self.model_name = model_name
    
    @abstractmethod
    def count_tokens(self, text: str) -> int:
        """Count tokens in text.
        
        Args:
            text: Text to count tokens for
            
        Returns:
            Number of tokens
        """
        pass
    
    @abstractmethod
    def count_message_tokens(self, messages: List[Dict[str, Any]]) -> int:
        """Count tokens in a list of messages.
        
        Args:
            messages: List of message dictionaries
            
        Returns:
            Number of tokens
        """
        pass
    
    def extract_usage_from_response(self, response: Any) -> TokenUsage:
        """Extract token usage from LLM response.
        
        Args:
            response: LLM response object
            
        Returns:
            TokenUsage object
        """
        # Default implementation returns empty usage
        return TokenUsage()
    
    def estimate_tool_tokens(self, tools: List[Dict[str, Any]]) -> int:
        """Estimate tokens used by tool definitions.
        
        Args:
            tools: List of tool definitions
            
        Returns:
            Estimated number of tokens
        """
        # Simple estimation based on JSON serialization
        import json
        try:
            tools_text = json.dumps(tools, separators=(',', ':'))
            return self.count_tokens(tools_text)
        except Exception:
            # Fallback estimation
            return len(tools) * 100  # Rough estimate

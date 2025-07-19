"""
Real tool outputs tracking for accurate token counting.

This module provides comprehensive tracking of MCP tool outputs
to ensure accurate token counting for tool responses.
"""

import logging
from typing import Any, Dict, List, Optional, Callable
from dataclasses import dataclass
import time

from .base import TokenUsage

logger = logging.getLogger(__name__)


@dataclass
class ToolOutputInfo:
    """Information about a tool output."""
    tool_name: str
    output_content: str
    output_length: int
    estimated_tokens: int
    timestamp: float
    step_number: Optional[int] = None


class ToolOutputTracker:
    """Tracks tool outputs for accurate token counting."""
    
    def __init__(self, token_counter=None):
        """Initialize tool output tracker.
        
        Args:
            token_counter: Token counter for estimating tool output tokens
        """
        self.token_counter = token_counter
        self.tool_outputs: List[ToolOutputInfo] = []
        self.callbacks: List[Callable[[ToolOutputInfo], None]] = []
        self._current_step = 0
        
    def track_tool_output(
        self, 
        tool_name: str, 
        output: Any, 
        step_number: Optional[int] = None
    ) -> ToolOutputInfo:
        """Track a tool output.
        
        Args:
            tool_name: Name of the tool that produced the output
            output: The tool output (will be converted to string)
            step_number: Optional step number in agent execution
            
        Returns:
            ToolOutputInfo object with tracking details
        """
        # Convert output to string
        output_str = str(output) if output is not None else ""
        output_length = len(output_str)
        
        # Estimate tokens
        estimated_tokens = 0
        if self.token_counter and output_str:
            try:
                estimated_tokens = self.token_counter.count_tokens(output_str)
            except Exception as e:
                logger.debug(f"Error estimating tokens for tool output: {e}")
                # Fallback estimation: ~4 characters per token
                estimated_tokens = output_length // 4
        
        # Create tool output info
        tool_info = ToolOutputInfo(
            tool_name=tool_name,
            output_content=output_str,
            output_length=output_length,
            estimated_tokens=estimated_tokens,
            timestamp=time.time(),
            step_number=step_number or self._current_step
        )
        
        # Store the output
        self.tool_outputs.append(tool_info)
        
        # Notify callbacks
        for callback in self.callbacks:
            try:
                callback(tool_info)
            except Exception as e:
                logger.debug(f"Error in tool output callback: {e}")
        
        logger.debug(f"🔧 Tracked tool output: {tool_name} -> {output_length} chars, ~{estimated_tokens} tokens")
        
        return tool_info
    
    def set_current_step(self, step_number: int) -> None:
        """Set the current step number for tracking."""
        self._current_step = step_number
    
    def add_callback(self, callback: Callable[[ToolOutputInfo], None]) -> None:
        """Add a callback for tool output tracking."""
        self.callbacks.append(callback)
    
    def remove_callback(self, callback: Callable[[ToolOutputInfo], None]) -> None:
        """Remove a callback for tool output tracking."""
        if callback in self.callbacks:
            self.callbacks.remove(callback)
    
    def get_total_tool_tokens(self) -> int:
        """Get total estimated tokens from all tool outputs."""
        return sum(output.estimated_tokens for output in self.tool_outputs)
    
    def get_tool_outputs_for_step(self, step_number: int) -> List[ToolOutputInfo]:
        """Get tool outputs for a specific step."""
        return [output for output in self.tool_outputs if output.step_number == step_number]
    
    def get_tool_outputs_summary(self) -> Dict[str, Any]:
        """Get a summary of all tool outputs."""
        if not self.tool_outputs:
            return {
                "total_outputs": 0,
                "total_tokens": 0,
                "total_length": 0,
                "tools_used": []
            }
        
        tools_used = list(set(output.tool_name for output in self.tool_outputs))
        total_tokens = sum(output.estimated_tokens for output in self.tool_outputs)
        total_length = sum(output.output_length for output in self.tool_outputs)
        
        return {
            "total_outputs": len(self.tool_outputs),
            "total_tokens": total_tokens,
            "total_length": total_length,
            "tools_used": tools_used,
            "outputs_by_tool": {
                tool: len([o for o in self.tool_outputs if o.tool_name == tool])
                for tool in tools_used
            }
        }
    
    def clear_outputs(self) -> None:
        """Clear all tracked tool outputs."""
        self.tool_outputs.clear()
        logger.debug("🧹 Cleared all tool output tracking data")
    
    def get_outputs_as_context_tokens(self) -> TokenUsage:
        """Get tool outputs formatted as context tokens for next LLM call."""
        total_tokens = self.get_total_tool_tokens()
        
        return TokenUsage(
            input_tokens=total_tokens,  # Tool outputs become input for next call
            output_tokens=0,
            tool_tokens=0
        )


class MCPToolOutputInterceptor:
    """Intercepts MCP tool outputs for tracking."""
    
    def __init__(self, tool_tracker: ToolOutputTracker):
        """Initialize MCP tool output interceptor.
        
        Args:
            tool_tracker: ToolOutputTracker instance to use
        """
        self.tool_tracker = tool_tracker
        self._original_methods = {}
    
    def install_on_adapter(self, adapter) -> None:
        """Install the interceptor on an MCP adapter.
        
        Args:
            adapter: The MCP adapter to intercept
        """
        if hasattr(adapter, '_call_tool'):
            # Store original method
            self._original_methods['_call_tool'] = adapter._call_tool
            
            # Replace with intercepting version
            adapter._call_tool = self._intercept_call_tool(adapter._call_tool)
            
            logger.debug("🔌 Installed tool output interceptor on adapter")
    
    def uninstall_from_adapter(self, adapter) -> None:
        """Uninstall the interceptor from an MCP adapter.
        
        Args:
            adapter: The MCP adapter to restore
        """
        if '_call_tool' in self._original_methods:
            adapter._call_tool = self._original_methods['_call_tool']
            del self._original_methods['_call_tool']
            
            logger.debug("🔌 Uninstalled tool output interceptor from adapter")
    
    def _intercept_call_tool(self, original_method):
        """Create an intercepting version of the call_tool method."""
        async def intercepted_call_tool(tool_name: str, tool_input: Dict[str, Any], **kwargs):
            # Call original method
            result = await original_method(tool_name, tool_input, **kwargs)
            
            # Track the output
            self.tool_tracker.track_tool_output(tool_name, result)
            
            return result
        
        return intercepted_call_tool


class LangChainToolOutputInterceptor:
    """Intercepts LangChain tool outputs for tracking."""
    
    def __init__(self, tool_tracker: ToolOutputTracker):
        """Initialize LangChain tool output interceptor.
        
        Args:
            tool_tracker: ToolOutputTracker instance to use
        """
        self.tool_tracker = tool_tracker
        self._intercepted_tools = {}
    
    def install_on_tools(self, tools: List[Any]) -> None:
        """Install the interceptor on LangChain tools.
        
        Args:
            tools: List of LangChain tools to intercept
        """
        for tool in tools:
            if hasattr(tool, '_run') and tool.name not in self._intercepted_tools:
                # Store original method
                self._intercepted_tools[tool.name] = tool._run
                
                # Replace with intercepting version
                tool._run = self._intercept_tool_run(tool.name, tool._run)
        
        logger.debug(f"🔌 Installed tool output interceptor on {len(self._intercepted_tools)} tools")
    
    def uninstall_from_tools(self, tools: List[Any]) -> None:
        """Uninstall the interceptor from LangChain tools.
        
        Args:
            tools: List of LangChain tools to restore
        """
        for tool in tools:
            if tool.name in self._intercepted_tools:
                tool._run = self._intercepted_tools[tool.name]
                del self._intercepted_tools[tool.name]
        
        logger.debug("🔌 Uninstalled tool output interceptor from tools")
    
    def _intercept_tool_run(self, tool_name: str, original_run):
        """Create an intercepting version of the tool run method."""
        def intercepted_run(*args, **kwargs):
            # Call original method
            result = original_run(*args, **kwargs)
            
            # Track the output
            self.tool_tracker.track_tool_output(tool_name, result)
            
            return result
        
        return intercepted_run


class UniversalToolOutputTracker:
    """Universal tool output tracker that works with multiple frameworks."""
    
    def __init__(self, token_counter=None):
        """Initialize universal tool output tracker.
        
        Args:
            token_counter: Token counter for estimating tool output tokens
        """
        self.tool_tracker = ToolOutputTracker(token_counter)
        self.mcp_interceptor = MCPToolOutputInterceptor(self.tool_tracker)
        self.langchain_interceptor = LangChainToolOutputInterceptor(self.tool_tracker)
        self._installed = False
    
    def install_tracking(self, adapter=None, tools=None) -> None:
        """Install tool output tracking on available components.
        
        Args:
            adapter: Optional MCP adapter to track
            tools: Optional LangChain tools to track
        """
        if adapter and not self._installed:
            self.mcp_interceptor.install_on_adapter(adapter)
        
        if tools and not self._installed:
            self.langchain_interceptor.install_on_tools(tools)
        
        self._installed = True
        logger.debug("🎯 Universal tool output tracking installed")
    
    def uninstall_tracking(self, adapter=None, tools=None) -> None:
        """Uninstall tool output tracking from components.
        
        Args:
            adapter: Optional MCP adapter to restore
            tools: Optional LangChain tools to restore
        """
        if adapter:
            self.mcp_interceptor.uninstall_from_adapter(adapter)
        
        if tools:
            self.langchain_interceptor.uninstall_from_tools(tools)
        
        self._installed = False
        logger.debug("🎯 Universal tool output tracking uninstalled")
    
    def track_manual_output(self, tool_name: str, output: Any, step_number: Optional[int] = None) -> ToolOutputInfo:
        """Manually track a tool output.
        
        Args:
            tool_name: Name of the tool
            output: The tool output
            step_number: Optional step number
            
        Returns:
            ToolOutputInfo object
        """
        return self.tool_tracker.track_tool_output(tool_name, output, step_number)
    
    def set_current_step(self, step_number: int) -> None:
        """Set the current step number."""
        self.tool_tracker.set_current_step(step_number)
    
    def add_callback(self, callback: Callable[[ToolOutputInfo], None]) -> None:
        """Add a callback for tool output events."""
        self.tool_tracker.add_callback(callback)
    
    def get_summary(self) -> Dict[str, Any]:
        """Get a summary of tracked tool outputs."""
        return self.tool_tracker.get_tool_outputs_summary()
    
    def get_context_tokens(self) -> TokenUsage:
        """Get tool outputs as context tokens for next LLM call."""
        return self.tool_tracker.get_outputs_as_context_tokens()
    
    def clear_tracking(self) -> None:
        """Clear all tracking data."""
        self.tool_tracker.clear_outputs()

"""Token usage tracking and aggregation."""

import asyncio
from collections import defaultdict, deque
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Any, Callable, Deque, Dict, List, Optional, Set
from uuid import uuid4

from .base import TokenUsage, TokenUsageSnapshot


@dataclass
class TokenTracker:
    """Tracks token usage across sessions and operations."""
    
    session_id: str = field(default_factory=lambda: str(uuid4()))
    agent_id: Optional[str] = None
    max_history_size: int = 1000
    enable_callbacks: bool = True
    
    def __post_init__(self):
        """Initialize tracking data structures."""
        self._cumulative_usage = TokenUsage()
        self._session_usage: Dict[str, TokenUsage] = defaultdict(TokenUsage)
        self._operation_usage: Dict[str, TokenUsage] = defaultdict(TokenUsage)
        self._history: Deque[TokenUsageSnapshot] = deque(maxlen=self.max_history_size)
        self._callbacks: Set[Callable[[TokenUsageSnapshot], None]] = set()
        self._lock = asyncio.Lock()
    
    async def track_usage(
        self,
        usage: TokenUsage,
        operation: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> TokenUsageSnapshot:
        """Track token usage for an operation.
        
        Args:
            usage: Token usage to track
            operation: Optional operation name
            metadata: Optional metadata
            
        Returns:
            Token usage snapshot
        """
        async with self._lock:
            # Update cumulative usage
            self._cumulative_usage = self._cumulative_usage.add(usage)
            
            # Update session usage
            self._session_usage[self.session_id] = self._session_usage[self.session_id].add(usage)
            
            # Update operation usage if specified
            if operation:
                self._operation_usage[operation] = self._operation_usage[operation].add(usage)
            
            # Create snapshot
            snapshot = TokenUsageSnapshot(
                timestamp=datetime.now(),
                session_id=self.session_id,
                agent_id=self.agent_id,
                operation=operation,
                usage=usage,
                cumulative_usage=self._cumulative_usage,
                metadata=metadata or {},
            )
            
            # Add to history
            self._history.append(snapshot)
            
            # Trigger callbacks
            if self.enable_callbacks:
                for callback in self._callbacks:
                    try:
                        callback(snapshot)
                    except Exception:
                        # Don't let callback errors break tracking
                        pass
            
            return snapshot
    
    def add_callback(self, callback: Callable[[TokenUsageSnapshot], None]) -> None:
        """Add a callback to be called when usage is tracked.
        
        Args:
            callback: Function to call with each snapshot
        """
        self._callbacks.add(callback)
    
    def remove_callback(self, callback: Callable[[TokenUsageSnapshot], None]) -> None:
        """Remove a callback.
        
        Args:
            callback: Function to remove
        """
        self._callbacks.discard(callback)
    
    def get_cumulative_usage(self) -> TokenUsage:
        """Get cumulative token usage."""
        return self._cumulative_usage
    
    def get_session_usage(self, session_id: Optional[str] = None) -> TokenUsage:
        """Get token usage for a session.
        
        Args:
            session_id: Session ID, defaults to current session
            
        Returns:
            Token usage for the session
        """
        session_id = session_id or self.session_id
        return self._session_usage.get(session_id, TokenUsage())
    
    def get_operation_usage(self, operation: str) -> TokenUsage:
        """Get token usage for an operation.
        
        Args:
            operation: Operation name
            
        Returns:
            Token usage for the operation
        """
        return self._operation_usage.get(operation, TokenUsage())
    
    def get_history(
        self,
        limit: Optional[int] = None,
        since: Optional[datetime] = None,
        operation: Optional[str] = None,
    ) -> List[TokenUsageSnapshot]:
        """Get usage history with optional filtering.
        
        Args:
            limit: Maximum number of snapshots to return
            since: Only return snapshots after this time
            operation: Only return snapshots for this operation
            
        Returns:
            List of token usage snapshots
        """
        history = list(self._history)
        
        # Filter by time
        if since:
            history = [h for h in history if h.timestamp >= since]
        
        # Filter by operation
        if operation:
            history = [h for h in history if h.operation == operation]
        
        # Apply limit
        if limit:
            history = history[-limit:]
        
        return history
    
    def get_usage_summary(self, since: Optional[datetime] = None) -> Dict[str, Any]:
        """Get a summary of token usage.
        
        Args:
            since: Only include usage after this time
            
        Returns:
            Usage summary dictionary
        """
        history = self.get_history(since=since)
        
        if not history:
            return {
                "total_operations": 0,
                "cumulative_usage": self._cumulative_usage.to_dict(),
                "average_tokens_per_operation": 0,
                "operations": {},
            }
        
        # Calculate operation-specific stats
        operation_stats = defaultdict(lambda: {"count": 0, "total_tokens": 0})
        total_operations = len(history)
        
        for snapshot in history:
            if snapshot.operation:
                op_stats = operation_stats[snapshot.operation]
                op_stats["count"] += 1
                op_stats["total_tokens"] += snapshot.usage.total_tokens
        
        # Convert to final format
        operations = {}
        for op, stats in operation_stats.items():
            operations[op] = {
                "count": stats["count"],
                "total_tokens": stats["total_tokens"],
                "average_tokens": stats["total_tokens"] / stats["count"] if stats["count"] > 0 else 0,
            }
        
        return {
            "total_operations": total_operations,
            "total_tokens": self._cumulative_usage.total_tokens,
            "total_input_tokens": self._cumulative_usage.input_tokens,
            "total_output_tokens": self._cumulative_usage.output_tokens,
            "total_tool_tokens": self._cumulative_usage.tool_tokens,
            "cumulative_usage": self._cumulative_usage.to_dict(),
            "average_tokens_per_operation": self._cumulative_usage.total_tokens / total_operations if total_operations > 0 else 0,
            "operations": operations,
        }
    
    def reset_session(self, new_session_id: Optional[str] = None) -> str:
        """Reset to a new session.
        
        Args:
            new_session_id: Optional new session ID
            
        Returns:
            New session ID
        """
        self.session_id = new_session_id or str(uuid4())
        return self.session_id
    
    def clear_history(self) -> None:
        """Clear usage history."""
        self._history.clear()
    
    def export_history(self, format: str = "json") -> str:
        """Export usage history.
        
        Args:
            format: Export format ("json" or "csv")
            
        Returns:
            Exported data as string
        """
        if format == "json":
            import json
            return json.dumps([snapshot.to_dict() for snapshot in self._history], indent=2)
        elif format == "csv":
            import csv
            import io
            
            output = io.StringIO()
            if self._history:
                fieldnames = list(self._history[0].to_dict().keys())
                writer = csv.DictWriter(output, fieldnames=fieldnames)
                writer.writeheader()
                for snapshot in self._history:
                    # Flatten nested dictionaries for CSV
                    row = snapshot.to_dict()
                    if isinstance(row.get('usage'), dict):
                        for key, value in row['usage'].items():
                            row[f'usage_{key}'] = value
                        del row['usage']
                    if isinstance(row.get('cumulative_usage'), dict):
                        for key, value in row['cumulative_usage'].items():
                            row[f'cumulative_usage_{key}'] = value
                        del row['cumulative_usage']
                    writer.writerow(row)
            
            return output.getvalue()
        else:
            raise ValueError(f"Unsupported format: {format}")

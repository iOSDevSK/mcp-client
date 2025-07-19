"""LangChain callback handler for universal token counting across different LLM providers."""

import logging
from typing import Any, Dict, List, Optional, Union

from langchain.callbacks.base import BaseCallbackHandler
from langchain.schema import LLMResult

from .base import TokenUsage

logger = logging.getLogger(__name__)


class UniversalTokenCountingCallback(BaseCallbackHandler):
    """Universal callback handler for token counting across different LLM providers.
    
    This callback extracts real token usage data from LLM responses and tracks it
    using the provided token tracker.
    """
    
    def __init__(self, token_tracker, agent_ref=None):
        """Initialize the callback handler.
        
        Args:
            token_tracker: TokenTracker instance to track usage
            agent_ref: Optional reference to the agent for metadata
        """
        self.token_tracker = token_tracker
        self.agent_ref = agent_ref
        self.current_step = 0
        self.current_operation = None
        self.recent_tool_outputs = []  # Store recent tool outputs for token estimation
        
    def on_llm_start(
        self, 
        serialized: Dict[str, Any], 
        prompts: List[str], 
        **kwargs: Any
    ) -> None:
        """Called when LLM starts running."""
        self.current_step += 1
        self.current_operation = f"agent_step_{self.current_step}"
        
        # Log the start of LLM call
        logger.debug(f"🚀 LLM call started - Step {self.current_step}")
        
    def on_llm_end(self, response: LLMResult, **kwargs: Any) -> None:
        """Called when LLM ends running and extract real token usage."""
        if not response or not response.generations:
            logger.warning("⚠️ No LLM response or generations found")
            return
            
        # Try to extract real token usage from different LLM providers
        token_usage = self._extract_token_usage(response)
        
        if token_usage and (token_usage.input_tokens > 0 or token_usage.output_tokens > 0):
            # Track the usage
            if self.token_tracker:
                import asyncio
                try:
                    # Try to run in existing event loop
                    loop = asyncio.get_running_loop()
                    loop.create_task(self._track_usage_async(token_usage))
                except RuntimeError:
                    # No event loop running, create one
                    asyncio.run(self._track_usage_async(token_usage))
                    
            logger.info(f"📊 Real token usage tracked: {token_usage.input_tokens} input + {token_usage.output_tokens} output")
        else:
            logger.warning("⚠️ Could not extract real token usage from LLM response")
            
    def on_chat_model_start(
        self,
        serialized: Dict[str, Any],
        messages: List[List],
        **kwargs: Any,
    ) -> None:
        """Called when chat model starts running."""
        self.current_step += 1
        self.current_operation = f"agent_step_{self.current_step}"
        logger.debug(f"🚀 Chat model call started - Step {self.current_step}")
            
    async def _track_usage_async(self, token_usage: TokenUsage) -> None:
        """Async wrapper for tracking usage."""
        await self.token_tracker.track_usage(
            token_usage,
            operation=self.current_operation,
            metadata={
                "step_number": self.current_step,
                "provider": self._detect_provider(),
                "agent_id": str(id(self.agent_ref)) if self.agent_ref else None,
            }
        )
        
    def _extract_token_usage(self, response: LLMResult) -> Optional[TokenUsage]:
        """Extract token usage from LLM response across different providers.
        
        Args:
            response: LLM response object
            
        Returns:
            TokenUsage object if extraction successful, None otherwise
        """
        # Debug: Print response structure
        logger.debug(f"🔍 Analyzing LLM response structure:")
        logger.debug(f"   • response type: {type(response)}")
        logger.debug(f"   • has llm_output: {hasattr(response, 'llm_output')}")
        logger.debug(f"   • has generations: {hasattr(response, 'generations')}")
        
        # Method 1: Check llm_output for token usage (common across providers)
        if hasattr(response, 'llm_output') and response.llm_output:
            llm_output = response.llm_output
            logger.debug(f"   • llm_output keys: {list(llm_output.keys()) if isinstance(llm_output, dict) else 'not dict'}")
            logger.debug(f"   • llm_output content: {llm_output}")
            
            # OpenAI format - ENHANCED: Check both dict and object formats
            if 'token_usage' in llm_output:
                usage = llm_output['token_usage']
                logger.debug(f"   ✅ REAL TOKENS from llm_output.token_usage: {usage}")
                
                # Handle both dict and object formats
                if isinstance(usage, dict):
                    return TokenUsage(
                        input_tokens=usage.get('prompt_tokens', 0),
                        output_tokens=usage.get('completion_tokens', 0),
                        tool_tokens=usage.get('tool_tokens', 0)
                    )
                else:
                    # Object format
                    return TokenUsage(
                        input_tokens=getattr(usage, 'prompt_tokens', 0),
                        output_tokens=getattr(usage, 'completion_tokens', 0),
                        tool_tokens=getattr(usage, 'tool_tokens', 0)
                    )
                
            # Anthropic/Claude format - ENHANCED: Check both dict and object formats
            if 'usage' in llm_output:
                usage = llm_output['usage']
                logger.debug(f"   ✅ REAL TOKENS from llm_output.usage: {usage}")
                
                if isinstance(usage, dict):
                    return TokenUsage(
                        input_tokens=usage.get('input_tokens', 0),
                        output_tokens=usage.get('output_tokens', 0),
                        tool_tokens=0
                    )
                else:
                    # Object format
                    return TokenUsage(
                        input_tokens=getattr(usage, 'input_tokens', 0),
                        output_tokens=getattr(usage, 'output_tokens', 0),
                        tool_tokens=0
                    )
        else:
            logger.debug(f"   • llm_output is None or empty")
        
        # Method 2: Check generations for usage metadata
        if hasattr(response, 'generations') and response.generations:
            logger.debug(f"   • generations count: {len(response.generations)}")
            for i, generation_list in enumerate(response.generations):
                logger.debug(f"   • generation_list {i} count: {len(generation_list)}")
                for j, generation in enumerate(generation_list):
                    logger.debug(f"   • generation {i}.{j} type: {type(generation)}")
                    
                    if hasattr(generation, 'generation_info') and generation.generation_info:
                        info = generation.generation_info
                        logger.debug(f"   • generation_info keys: {list(info.keys()) if isinstance(info, dict) else 'not dict'}")
                        logger.debug(f"   • generation_info content: {info}")
                        
                        # Check for usage in generation info
                        if 'usage' in info:
                            usage = info['usage']
                            logger.debug(f"   ✅ Found usage in generation_info: {usage}")
                            return TokenUsage(
                                input_tokens=usage.get('input_tokens', usage.get('prompt_tokens', 0)),
                                output_tokens=usage.get('output_tokens', usage.get('completion_tokens', 0)),
                                tool_tokens=0
                            )
                            
                        # Check for token_usage in generation info (OpenAI format)
                        if 'token_usage' in info:
                            usage = info['token_usage']
                            logger.debug(f"   ✅ Found token_usage in generation_info: {usage}")
                            return TokenUsage(
                                input_tokens=usage.get('prompt_tokens', 0),
                                output_tokens=usage.get('completion_tokens', 0),
                                tool_tokens=0
                            )
                            
                    # Check message usage metadata (for newer LangChain versions)
                    if hasattr(generation, 'message') and generation.message:
                        message = generation.message
                        logger.debug(f"   • message type: {type(message)}")
                        
                        # Anthropic usage_metadata format - FIXED: Check for dict keys properly
                        if hasattr(message, 'usage_metadata') and message.usage_metadata:
                            usage = message.usage_metadata
                            logger.debug(f"   ✅ Found usage_metadata: {usage}")
                            logger.debug(f"   • usage_metadata type: {type(usage)}")
                            
                            # Handle both dict and object formats
                            if isinstance(usage, dict):
                                if 'input_tokens' in usage and 'output_tokens' in usage:
                                    logger.debug(f"   ✅ REAL TOKENS from usage_metadata dict: {usage['input_tokens']} + {usage['output_tokens']}")
                                    return TokenUsage(
                                        input_tokens=usage['input_tokens'],
                                        output_tokens=usage['output_tokens'],
                                        tool_tokens=0
                                    )
                            else:
                                # Handle object format
                                if hasattr(usage, 'input_tokens') and hasattr(usage, 'output_tokens'):
                                    input_tokens = getattr(usage, 'input_tokens', 0)
                                    output_tokens = getattr(usage, 'output_tokens', 0)
                                    logger.debug(f"   ✅ REAL TOKENS from usage_metadata object: {input_tokens} + {output_tokens}")
                                    return TokenUsage(
                                        input_tokens=input_tokens,
                                        output_tokens=output_tokens,
                                        tool_tokens=0
                                    )
                        
                        # Response metadata format
                        if hasattr(message, 'response_metadata') and message.response_metadata:
                            metadata = message.response_metadata
                            logger.debug(f"   • response_metadata keys: {list(metadata.keys()) if isinstance(metadata, dict) else 'not dict'}")
                            logger.debug(f"   • response_metadata content: {metadata}")
                            if 'usage' in metadata:
                                usage = metadata['usage']
                                logger.debug(f"   ✅ Found usage in response_metadata: {usage}")
                                return TokenUsage(
                                    input_tokens=usage.get('input_tokens', usage.get('prompt_tokens', 0)),
                                    output_tokens=usage.get('output_tokens', usage.get('completion_tokens', 0)),
                                    tool_tokens=0
                                )
                            
                            # Check for token_usage in response_metadata (OpenAI format)
                            if 'token_usage' in metadata:
                                usage = metadata['token_usage']
                                logger.debug(f"   ✅ Found token_usage in response_metadata: {usage}")
                                return TokenUsage(
                                    input_tokens=usage.get('prompt_tokens', 0),
                                    output_tokens=usage.get('completion_tokens', 0),
                                    tool_tokens=0
                                )
        
        # Method 3: Check response-level metadata
        if hasattr(response, 'response_metadata') and response.response_metadata:
            metadata = response.response_metadata
            logger.debug(f"   • response-level metadata keys: {list(metadata.keys()) if isinstance(metadata, dict) else 'not dict'}")
            if 'usage' in metadata:
                usage = metadata['usage']
                logger.debug(f"   ✅ Found usage in response-level metadata: {usage}")
                return TokenUsage(
                    input_tokens=usage.get('input_tokens', usage.get('prompt_tokens', 0)),
                    output_tokens=usage.get('output_tokens', usage.get('completion_tokens', 0)),
                    tool_tokens=0
                )
        
        logger.debug("❌ Could not extract token usage from LLM response")
        
        # Fallback: Use tiktoken estimation for streaming responses
        logger.debug("🔄 Attempting fallback token estimation...")
        return self._fallback_token_estimation(response)
        
    def _fallback_token_estimation(self, response: LLMResult) -> Optional[TokenUsage]:
        """Fallback token estimation when real usage data is not available."""
        try:
            # Try to get the actual response text
            response_text = ""
            has_tool_calls = False
            
            if hasattr(response, 'generations') and response.generations:
                for generation_list in response.generations:
                    for generation in generation_list:
                        if hasattr(generation, 'text'):
                            response_text += generation.text
                        elif hasattr(generation, 'message') and hasattr(generation.message, 'content'):
                            response_text += str(generation.message.content)
                        
                        # Check if this is a tool call
                        if hasattr(generation, 'generation_info') and generation.generation_info:
                            finish_reason = generation.generation_info.get('finish_reason')
                            if finish_reason == 'tool_calls':
                                has_tool_calls = True
                                # For tool calls, estimate minimal output tokens
                                response_text = "[TOOL_CALL]"  # Placeholder for estimation
            
            # For tool calls, we still want to estimate even without response text
            if not response_text and not has_tool_calls:
                logger.debug("❌ No response text found for fallback estimation")
                return None
            
            # Use tiktoken for estimation (better than nothing)
            try:
                import tiktoken
                
                # Use appropriate encoding for the model
                model_name = self._detect_model_name(response)
                if 'gpt-4' in model_name.lower():
                    encoding = tiktoken.encoding_for_model("gpt-4")
                elif 'gpt-3.5' in model_name.lower():
                    encoding = tiktoken.encoding_for_model("gpt-3.5-turbo")
                else:
                    encoding = tiktoken.get_encoding("cl100k_base")  # Default for GPT-4
                
                # Estimate output tokens from response
                output_tokens = len(encoding.encode(response_text))
                
                # Get base context tokens (system prompt + tool definitions + conversation history)
                base_context_tokens = self._estimate_agent_context_tokens()
                
                # Add tokens from recent tool outputs (MCP responses) - THIS IS THE KEY FIX!
                tool_output_tokens = 0
                for tool_output in self.recent_tool_outputs:
                    if tool_output:
                        tool_tokens = len(encoding.encode(str(tool_output)))
                        tool_output_tokens += tool_tokens
                        logger.debug(f"   • Tool output tokens: ~{tool_tokens}")
                
                # Total input = base context + tool outputs
                input_tokens = base_context_tokens + tool_output_tokens
                
                logger.debug(f"   • Tool outputs count: {len(self.recent_tool_outputs)}")
                logger.debug(f"   • Base context tokens: {base_context_tokens}")
                logger.debug(f"   • Tool output tokens: {tool_output_tokens}")
                
                logger.debug(f"🔄 Fallback estimation: ~{input_tokens} input + {output_tokens} output tokens")
                
                return TokenUsage(
                    input_tokens=input_tokens,
                    output_tokens=output_tokens,
                    tool_tokens=0
                )
                
            except ImportError:
                logger.debug("❌ tiktoken not available for fallback estimation")
                return None
            except Exception as e:
                logger.debug(f"❌ Fallback estimation failed: {e}")
                return None
                
        except Exception as e:
            logger.debug(f"❌ Fallback token estimation error: {e}")
            return None
    
    def _detect_model_name(self, response: LLMResult) -> str:
        """Detect model name from response."""
        # Try to get model name from generation info
        if hasattr(response, 'generations') and response.generations:
            for generation_list in response.generations:
                for generation in generation_list:
                    if hasattr(generation, 'generation_info') and generation.generation_info:
                        info = generation.generation_info
                        if 'model_name' in info:
                            return info['model_name']
                    
                    if hasattr(generation, 'message') and hasattr(generation.message, 'response_metadata'):
                        metadata = generation.message.response_metadata
                        if 'model_name' in metadata:
                            return metadata['model_name']
        
        # Fallback to agent's LLM model name
        if self.agent_ref and hasattr(self.agent_ref, 'llm'):
            llm = self.agent_ref.llm
            if hasattr(llm, 'model_name'):
                return llm.model_name
            elif hasattr(llm, 'model'):
                return llm.model
        
        return 'gpt-4o'  # Default fallback
        
    def _detect_provider(self) -> str:
        """Detect the LLM provider based on available information."""
        if self.agent_ref and hasattr(self.agent_ref, 'llm'):
            llm = self.agent_ref.llm
            llm_class = llm.__class__.__name__.lower()
            
            if 'openai' in llm_class or 'gpt' in llm_class:
                return 'openai'
            elif 'anthropic' in llm_class or 'claude' in llm_class:
                return 'anthropic'
            elif 'google' in llm_class or 'gemini' in llm_class:
                return 'google'
            else:
                return llm_class
                
        return 'unknown'
        
    def on_llm_error(
        self, 
        error: Union[Exception, KeyboardInterrupt], 
        **kwargs: Any
    ) -> None:
        """Called when LLM errors."""
        logger.error(f"❌ LLM error in step {self.current_step}: {error}")
        
    def on_tool_start(
        self, 
        serialized: Dict[str, Any], 
        input_str: str, 
        **kwargs: Any
    ) -> None:
        """Called when tool starts running."""
        tool_name = serialized.get('name', 'unknown_tool')
        logger.debug(f"🔧 Tool started: {tool_name}")
        
    def on_tool_end(self, output: str, **kwargs: Any) -> None:
        """Called when tool ends running."""
        logger.debug(f"✅ Tool completed")
        logger.debug(f"🔧 Tool output type: {type(output)}")
        logger.debug(f"🔧 Tool output length: {len(str(output)) if output else 0}")
        logger.debug(f"🔧 Tool output preview: {str(output)[:200]}..." if output else "No output")
        
        # Store tool output for token estimation - ALWAYS store, even if empty
        # LangChain sometimes calls this before MCP adapter processes the result
        output_str = str(output) if output else ""
        self.recent_tool_outputs.append(output_str)
        
        # Keep only last 5 tool outputs to avoid memory issues
        if len(self.recent_tool_outputs) > 5:
            self.recent_tool_outputs.pop(0)
            
        logger.debug(f"🔧 Stored tool output (length: {len(output_str)}), total count: {len(self.recent_tool_outputs)}")
        
        # Also check if we can get the actual tool result from kwargs
        if 'run_id' in kwargs or 'parent_run_id' in kwargs:
            logger.debug(f"🔧 Tool run metadata: {kwargs}")
        
    def on_tool_error(
        self, 
        error: Union[Exception, KeyboardInterrupt], 
        **kwargs: Any
    ) -> None:
        """Called when tool errors."""
        logger.error(f"❌ Tool error: {error}")
    
    def _estimate_agent_context_tokens(self) -> int:
        """Estimate context tokens from agent (system prompt + tool definitions + conversation history)."""
        if not self.agent_ref:
            return 3000  # Fallback
        
        try:
            import tiktoken
            
            # Use appropriate encoding for the model
            model_name = self._detect_model_name(None)
            if 'gpt-4' in model_name.lower():
                encoding = tiktoken.encoding_for_model("gpt-4")
            elif 'gpt-3.5' in model_name.lower():
                encoding = tiktoken.encoding_for_model("gpt-3.5-turbo")
            else:
                encoding = tiktoken.get_encoding("cl100k_base")  # Default for GPT-4
            
            total_tokens = 0
            
            # 1. System prompt tokens
            if hasattr(self.agent_ref, '_system_message') and self.agent_ref._system_message:
                system_content = self.agent_ref._system_message.content
                system_tokens = len(encoding.encode(system_content))
                total_tokens += system_tokens
                logger.debug(f"   • System prompt tokens: {system_tokens}")
            
            # 2. Tool definition tokens
            if hasattr(self.agent_ref, '_tools') and self.agent_ref._tools:
                import json
                tool_defs = []
                for tool in self.agent_ref._tools:
                    tool_def = {
                        "name": tool.name,
                        "description": tool.description,
                    }
                    if hasattr(tool, 'args_schema') and tool.args_schema:
                        try:
                            tool_def["parameters"] = tool.args_schema.model_json_schema()
                        except:
                            try:
                                tool_def["parameters"] = tool.args_schema.schema()
                            except:
                                tool_def["parameters"] = {}
                    tool_defs.append(tool_def)
                
                tool_json = json.dumps(tool_defs)
                tool_tokens = len(encoding.encode(tool_json))
                total_tokens += tool_tokens
                logger.debug(f"   • Tool definition tokens: {tool_tokens}")
            
            # 3. Conversation history tokens - FIXED: Get current conversation history
            conversation_history = []
            if hasattr(self.agent_ref, '_conversation_history'):
                conversation_history = self.agent_ref._conversation_history
            elif hasattr(self.agent_ref, 'get_conversation_history'):
                conversation_history = self.agent_ref.get_conversation_history()
            
            if conversation_history:
                history_tokens = 0
                logger.debug(f"   • Processing {len(conversation_history)} messages in conversation history")
                for i, msg in enumerate(conversation_history):
                    if hasattr(msg, 'content') and msg.content:
                        msg_tokens = len(encoding.encode(str(msg.content)))
                        history_tokens += msg_tokens
                        msg_type = type(msg).__name__
                        content_preview = str(msg.content)[:50].replace('\n', ' ')
                        logger.debug(f"     - Message {i+1} ({msg_type}): {msg_tokens} tokens - {content_preview}...")
                total_tokens += history_tokens
                logger.debug(f"   • Conversation history tokens: {history_tokens}")
            else:
                logger.debug(f"   • Conversation history tokens: 0 (no history)")
            
            # 4. Add some overhead for LangChain formatting
            overhead_tokens = int(total_tokens * 0.1)  # 10% overhead
            total_tokens += overhead_tokens
            logger.debug(f"   • LangChain overhead tokens: {overhead_tokens}")
            
            logger.debug(f"   • Total agent context tokens: {total_tokens}")
            return total_tokens
            
        except Exception as e:
            logger.debug(f"❌ Error estimating agent context tokens: {e}")
            return 12000  # Better fallback based on our debug results

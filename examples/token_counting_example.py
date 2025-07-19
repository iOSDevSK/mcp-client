#!/usr/bin/env python3
"""Example demonstrating token counting functionality in MCP Use."""

import asyncio
import json
from typing import Dict, Any

from mcp_use import MCPClient
from mcp_use.agents.mcpagent import MCPAgent
from mcp_use.token_counting import TokenUsageSnapshot


def token_usage_callback(snapshot: TokenUsageSnapshot):
    """Callback function to handle token usage updates."""
    print(f"\n📊 Token Usage Update:")
    print(f"   Operation: {snapshot.operation}")
    print(f"   Input tokens: {snapshot.usage.input_tokens}")
    print(f"   Output tokens: {snapshot.usage.output_tokens}")
    print(f"   Tool tokens: {snapshot.usage.tool_tokens}")
    print(f"   Total tokens: {snapshot.usage.total_tokens}")
    print(f"   Cumulative total: {snapshot.cumulative_usage.total_tokens}")


async def demonstrate_token_counting():
    """Demonstrate token counting with MCP Use."""
    
    # Initialize client with token counting enabled
    client = MCPClient(
        config={
            "mcpServers": {
                "filesystem": {
                    "command": "npx",
                    "args": ["-y", "@modelcontextprotocol/server-filesystem", "/tmp"]
                }
            }
        }
    )
    
    try:
        # Connect to server
        print("🔌 Connecting to filesystem server...")
        session = await client.create_session("filesystem")
        
        # Create an agent with token counting enabled (requires a model)
        try:
            # This example assumes you have OpenAI or Anthropic configured
            # Replace with your preferred model
            from langchain_openai import ChatOpenAI
            model = ChatOpenAI(model="gpt-4o-mini")
            
            agent = MCPAgent(
                llm=model,
                client=client,
                enable_token_counting=True,
                token_tracking_callbacks=[token_usage_callback]
            )
            
            print("\n🤖 Agent created with token counting enabled")
            
            # Example interaction
            result = await agent.run("List the files in the current directory")
            
            print(f"\n💬 Agent response: {result}")
            
            # Display token usage statistics
            token_stats = agent.get_token_usage()
            if token_stats:
                print(f"\n📊 Agent Token Statistics:")
                print(json.dumps(token_stats, indent=2))
            
            # Export token history
            history = agent.export_token_history()
            if history:
                print(f"\n📜 Token History (first 500 chars): {history[:500]}...")
        
        except ImportError:
            print("\n⚠️  No language model available. Skipping agent demonstration.")
            print("Install langchain-openai or langchain-anthropic to test agent token counting.")
        
    finally:
        # Clean up
        await client.close_all_sessions()
        print("\n✅ Session closed")


async def demonstrate_token_counter_types():
    """Demonstrate different token counter types."""
    from mcp_use.token_counting import get_token_counter
    
    print("\n🔢 Testing different token counters:")
    
    sample_text = "Hello, this is a sample text for token counting. It includes various punctuation!"
    
    # Test default counter
    default_counter = get_token_counter()
    default_tokens = default_counter.count_tokens(sample_text)
    print(f"Default counter: {default_tokens} tokens")
    
    # Test OpenAI counter
    openai_counter = get_token_counter("gpt-4")
    openai_tokens = openai_counter.count_tokens(sample_text)
    print(f"OpenAI counter (gpt-4): {openai_tokens} tokens")
    
    # Test Anthropic counter
    anthropic_counter = get_token_counter("claude-3-sonnet")
    anthropic_tokens = anthropic_counter.count_tokens(sample_text)
    print(f"Anthropic counter (claude-3-sonnet): {anthropic_tokens} tokens")
    
    # Test message counting
    messages = [
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": "What is the weather like?"},
        {"role": "assistant", "content": "I don't have access to current weather data."}
    ]
    
    message_tokens = openai_counter.count_message_tokens(messages)
    print(f"Message tokens (OpenAI): {message_tokens} tokens")


if __name__ == "__main__":
    print("🚀 MCP Use Token Counting Example")
    
    # Run token counter demonstration
    asyncio.run(demonstrate_token_counter_types())
    
    # Run full token counting demonstration
    asyncio.run(demonstrate_token_counting())

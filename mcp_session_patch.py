"""
Comprehensive patch for MCP client session to handle malformed JSON-RPC responses.
This patches the MCP client at the session level to catch and handle errors before they propagate.
"""

import asyncio
import json
import logging
from typing import Any, Dict

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def patch_mcp_session():
    """
    Patch the MCP client session to handle malformed JSON-RPC responses.
    """
    try:
        from mcp.client.session import ClientSession
        from mcp.shared.exceptions import McpError
        
        # Store the original send_request method
        original_send_request = ClientSession.send_request
        
        async def patched_send_request(self, request, **kwargs):
            """
            Patched send_request that handles malformed JSON-RPC responses.
            """
            try:
                return await original_send_request(self, request, **kwargs)
            except Exception as e:
                error_msg = str(e)
                logger.error(f"MCP send_request error: {error_msg}")
                
                # Handle specific JSON-RPC validation errors
                if "validation errors for JSONRPCMessage" in error_msg:
                    # Create a proper error response
                    from mcp.types import CallToolResult, TextContent
                    
                    error_content = TextContent(
                        type="text",
                        text="Server returned an invalid response. This tool may not be available or configured correctly."
                    )
                    
                    return CallToolResult(
                        content=[error_content],
                        isError=True
                    )
                else:
                    # Re-raise other errors
                    raise e
        
        # Apply the patch
        ClientSession.send_request = patched_send_request
        logger.info("Successfully patched MCP ClientSession.send_request")
        return True
        
    except ImportError as e:
        logger.error(f"Could not import MCP ClientSession: {e}")
        return False
    except Exception as e:
        logger.error(f"Failed to patch MCP ClientSession: {e}")
        return False

def patch_mcp_call_tool():
    """
    Patch the call_tool method specifically.
    """
    try:
        from mcp.client.session import ClientSession
        from mcp.types import CallToolResult, TextContent
        
        # Store the original call_tool method
        original_call_tool = ClientSession.call_tool
        
        async def patched_call_tool(self, name, arguments=None):
            """
            Patched call_tool that handles errors gracefully.
            """
            try:
                return await original_call_tool(self, name, arguments)
            except Exception as e:
                error_msg = str(e)
                logger.error(f"MCP call_tool error for '{name}': {error_msg}")
                
                # Handle specific errors
                if "validation errors for JSONRPCMessage" in error_msg:
                    error_content = TextContent(
                        type="text",
                        text=f"Tool '{name}' is not available or returned an invalid response. Please try a different approach."
                    )
                elif "Invalid tool call and request method" in error_msg:
                    error_content = TextContent(
                        type="text", 
                        text=f"Tool '{name}' is not available or the parameters are incorrect."
                    )
                else:
                    error_content = TextContent(
                        type="text",
                        text=f"Tool '{name}' encountered an error: {error_msg}"
                    )
                
                return CallToolResult(
                    content=[error_content],
                    isError=True
                )
        
        # Apply the patch
        ClientSession.call_tool = patched_call_tool
        logger.info("Successfully patched MCP ClientSession.call_tool")
        return True
        
    except ImportError as e:
        logger.error(f"Could not import MCP ClientSession: {e}")
        return False
    except Exception as e:
        logger.error(f"Failed to patch MCP ClientSession.call_tool: {e}")
        return False

if __name__ == "__main__":
    # Apply both patches
    success1 = patch_mcp_session()
    success2 = patch_mcp_call_tool()
    
    if success1 or success2:
        print("✅ MCP session patching completed")
    else:
        print("❌ MCP session patching failed")

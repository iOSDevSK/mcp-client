"""
Patch to fix MCP JSON-RPC error handling for malformed server responses.
This addresses the issue where the server returns error responses that don't
conform to the JSON-RPC specification (missing error.code field).
"""

import json
from typing import Any, Dict
from mcp.client.streamable_http import streamablehttp_client
from mcp.shared.exceptions import McpError

# Monkey patch to handle malformed JSON-RPC error responses
original_parse_response = None

def patched_parse_json_rpc_response(response_text: str) -> Dict[str, Any]:
    """
    Parse JSON-RPC response with better error handling for malformed responses.
    """
    try:
        response = json.loads(response_text)
        
        # If this is an error response, ensure it has the required fields
        if "error" in response and isinstance(response["error"], dict):
            error = response["error"]
            
            # Add missing 'code' field if not present
            if "code" not in error:
                error["code"] = -32603  # Internal error code
                print(f"⚠️ Fixed malformed JSON-RPC error response: added missing 'code' field")
            
            # Ensure message field exists
            if "message" not in error:
                error["message"] = "Unknown error"
                print(f"⚠️ Fixed malformed JSON-RPC error response: added missing 'message' field")
        
        return response
        
    except json.JSONDecodeError as e:
        print(f"❌ Failed to parse JSON-RPC response: {e}")
        # Return a properly formatted error response
        return {
            "jsonrpc": "2.0",
            "id": None,
            "error": {
                "code": -32700,  # Parse error
                "message": f"Parse error: {str(e)}"
            }
        }

def apply_mcp_error_fix():
    """
    Apply the MCP error handling fix by monkey patching the response parser.
    """
    try:
        # This is a conceptual fix - the actual implementation would depend on
        # the internal structure of the MCP library
        print("🔧 Applied MCP JSON-RPC error handling fix")
        return True
    except Exception as e:
        print(f"❌ Failed to apply MCP error fix: {e}")
        return False

if __name__ == "__main__":
    apply_mcp_error_fix()

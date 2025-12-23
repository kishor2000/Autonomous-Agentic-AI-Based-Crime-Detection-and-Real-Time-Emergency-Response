"""
COMPREHENSIVE GUIDE: Creating Custom MCP Tools
===============================================

This guide walks you through creating your own MCP tools step-by-step.
"""

# ============================================================================
# PART 1: UNDERSTANDING THE ARCHITECTURE
# ============================================================================

"""
MCP Server Structure (your case):

┌─────────────────────────────────────────────────────────────────┐
│ MCP Server Process (mcp_server.py)                              │
│                                                                  │
│  ┌────────────────────────────────────────────────────────────┐ │
│  │ Tool 1: extract_frames                                     │ │
│  │  - Defined in @app.list_tools()                            │ │
│  │  - Implemented in @app.call_tool()                         │ │
│  │  - Uses FrameExtractor class                               │ │
│  └────────────────────────────────────────────────────────────┘ │
│                                                                  │
│  ┌────────────────────────────────────────────────────────────┐ │
│  │ Tool 2: describe_frames                                    │ │
│  │  - Defined in @app.list_tools()                            │ │
│  │  - Implemented in @app.call_tool()                         │ │
│  │  - Uses VLMProcessor class                                 │ │
│  └────────────────────────────────────────────────────────────┘ │
│                                                                  │
│  ┌────────────────────────────────────────────────────────────┐ │
│  │ Tool 3: get_video_info (NEW - we just added!)              │ │
│  │  - Defined in @app.list_tools()                            │ │
│  │  - Implemented in @app.call_tool()                         │ │
│  │  - Uses VideoStats class                                   │ │
│  └────────────────────────────────────────────────────────────┘ │
│                                                                  │
│  Communicates via STDIN/STDOUT                                 │
└─────────────────────────────────────────────────────────────────┘
                          ↕ JSON-RPC Protocol
┌─────────────────────────────────────────────────────────────────┐
│ MCP Client (client.py)                                          │
│  - Launches server as subprocess                               │
│  - Sends requests: session.call_tool("tool_name", {...})      │
│  - Receives responses                                           │
└─────────────────────────────────────────────────────────────────┘
"""

# ============================================================================
# PART 2: STEP-BY-STEP TUTORIAL - CREATE A "reverse_string" TOOL
# ============================================================================

"""
STEP 1: Create a new functionality module (optional but recommended)
────────────────────────────────────────────────────────────────────

File: server/string_tools.py

    class StringProcessor:
        def reverse_string(self, text: str) -> str:
            return text[::-1]
        
        def uppercase_string(self, text: str) -> str:
            return text.upper()


STEP 2: Update mcp_server.py - Add lazy initializer
──────────────────────────────────────────────────

    from string_tools import StringProcessor
    
    _string_processor: Optional[StringProcessor] = None
    
    def get_string_processor() -> StringProcessor:
        global _string_processor
        if _string_processor is None:
            _string_processor = StringProcessor()
        return _string_processor


STEP 3: Update mcp_server.py - Add tool definition in @app.list_tools()
────────────────────────────────────────────────────────────────────────

    @app.list_tools()
    async def list_tools() -> List[Tool]:
        return [
            # ... existing tools ...
            Tool(
                name="reverse_string",
                description="Reverse a string",
                inputSchema={
                    "type": "object",
                    "properties": {
                        "text": {"type": "string", "description": "Text to reverse"}
                    },
                    "required": ["text"]
                }
            ),
            Tool(
                name="uppercase_string",
                description="Convert text to uppercase",
                inputSchema={
                    "type": "object",
                    "properties": {
                        "text": {"type": "string", "description": "Text to uppercase"}
                    },
                    "required": ["text"]
                }
            )
        ]


STEP 4: Update mcp_server.py - Add handler in @app.call_tool()
──────────────────────────────────────────────────────────────

    @app.call_tool()
    async def call_tool(name: str, arguments: dict) -> List[TextContent]:
        try:
            if name == "extract_frames":
                # ... existing code ...
                
            elif name == "reverse_string":
                text = arguments["text"]
                processor = get_string_processor()
                result = processor.reverse_string(text)
                return [TextContent(type="text", text=json.dumps({"reversed": result}))]
            
            elif name == "uppercase_string":
                text = arguments["text"]
                processor = get_string_processor()
                result = processor.uppercase_string(text)
                return [TextContent(type="text", text=json.dumps({"uppercase": result}))]
            
            else:
                return [TextContent(type="text", text=json.dumps({"error": f"Unknown tool: {name}"}))]
        
        except Exception as e:
            return [TextContent(type="text", text=json.dumps({"error": str(e)}))]


STEP 5: Use the tool in your client
────────────────────────────────────

    async def main():
        async with stdio_client(server_params) as (read, write):
            async with ClientSession(read, write) as session:
                await session.initialize()
                
                # Call your new tool
                result = await session.call_tool(
                    "reverse_string",
                    {"text": "Hello World"}
                )
                
                output = json.loads(result.content[0].text)
                print(output["reversed"])  # Output: "dlroW olleH"
"""

# ============================================================================
# PART 3: KEY PRINCIPLES FOR CREATING TOOLS
# ============================================================================

"""
1. ALWAYS RETURN VALID JSON
   ────────────────────────
   Tools MUST return valid JSON text via TextContent.
   
   ✓ CORRECT:
   return [TextContent(type="text", text=json.dumps({"result": value}))]
   
   ✗ WRONG:
   return [TextContent(type="text", text=f"Result is {value}")]


2. DEFINE CLEAR INPUT SCHEMAS
   ────────────────────────────
   The inputSchema tells clients what parameters to send.
   
   Tool(
       name="my_tool",
       inputSchema={
           "type": "object",
           "properties": {
               "param1": {"type": "string", "description": "What is this?"},
               "param2": {"type": "integer", "description": "Optional param"}
           },
           "required": ["param1"]  # param2 is optional
       }
   )


3. HANDLE ERRORS GRACEFULLY
   ─────────────────────────
   Always wrap tool logic in try-except and return JSON errors.
   
   @app.call_tool()
   async def call_tool(name: str, arguments: dict):
       try:
           if name == "my_tool":
               result = do_something(arguments)
               return [TextContent(type="text", text=json.dumps({"result": result}))]
       except ValueError as e:
           return [TextContent(type="text", text=json.dumps({"error": str(e)}))]


4. USE LAZY INITIALIZATION
   ────────────────────────
   Only create expensive objects (models, extractors) when first needed.
   
   _my_processor = None
   
   def get_my_processor():
       global _my_processor
       if _my_processor is None:
           _my_processor = MyProcessor()  # Only created once
       return _my_processor
   
   # In tool handler:
   processor = get_my_processor()  # Returns cached instance


5. WRITE CLEAR DESCRIPTIONS
   ──────────────────────────
   Clients use your description to decide which tool to call.
   
   ✓ GOOD: "Extract the top 5 frames from video sorted by anomaly score"
   ✗ VAGUE: "Process video"


6. USE CONSISTENT RETURN FORMAT
   ──────────────────────────────
   Keep the structure consistent so clients know what to expect.
   
   Tool always returns: {"result": {...}, "metadata": {...}}
   OR
   Tool always returns: {"data": [...], "count": N}
"""

# ============================================================================
# PART 4: EXAMPLE - CREATE A TOOL THAT CALLS ANOTHER TOOL
# ============================================================================

"""
You can also create tools that use other tools!

Example: "analyze_video" tool that internally calls:
  1. extract_frames
  2. describe_frames
  3. get_video_info
  4. summarize results

    elif name == "analyze_video":
        video_path = arguments["video_path"]
        
        # Call extract_frames
        extractor = get_frame_extractor()
        frames_result = extractor.extract_frames(video_path, k=5)
        
        # Call describe_frames
        vlm = get_vlm_processor()
        descriptions = vlm.describe_frames(frames_result["frames"])
        
        # Call get_video_info
        stats = get_video_stats()
        info = stats.get_video_info(video_path)
        
        # Combine results
        summary = {
            "video_info": info,
            "extracted_frames": len(frames_result["frames"]),
            "descriptions": descriptions,
            "total_analysis_time": "..."
        }
        
        return [TextContent(type="text", text=json.dumps(summary))]
"""

# ============================================================================
# PART 5: TESTING YOUR TOOLS
# ============================================================================

"""
Quick test script:

    import asyncio
    import json
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client
    
    async def test():
        server_params = StdioServerParameters(
            command="python",
            args=["server/mcp_server.py"]
        )
        
        async with stdio_client(server_params) as (read, write):
            async with ClientSession(read, write) as session:
                await session.initialize()
                
                # Test your new tool
                result = await session.call_tool(
                    "my_new_tool",
                    {"param": "value"}
                )
                
                print(json.loads(result.content[0].text))
    
    asyncio.run(test())
"""

# ============================================================================
# SUMMARY
# ============================================================================

"""
To create a new MCP tool, follow this checklist:

☐ 1. Create functionality in a new module (e.g., server/my_module.py)
☐ 2. Add lazy initializer in mcp_server.py
☐ 3. Add Tool definition in @app.list_tools()
☐ 4. Add handler logic in @app.call_tool()
☐ 5. Test with test script
☐ 6. Update client to use the new tool via session.call_tool()

That's it! You now have a new MCP tool available to your client.
"""

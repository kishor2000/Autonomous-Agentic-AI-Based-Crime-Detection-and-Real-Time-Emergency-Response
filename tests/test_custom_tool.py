"""
Simple example showing how to create and use a custom MCP tool.
This demonstrates the get_video_info tool we just added.
"""
import asyncio
import json
import sys
from pathlib import Path

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client


async def test_custom_tool():
    """Test the new get_video_info tool."""
    
    # Setup server
    server_script = Path(__file__).parent / "server" / "mcp_server.py"
    server_params = StdioServerParameters(
        command="python",
        args=[str(server_script.resolve())]
    )
    
    # Connect to server
    async with stdio_client(server_params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            print("✓ Connected to MCP server\n")
            
            # Call the new get_video_info tool
            video_path = "snatching.mp4"
            print(f"Calling get_video_info tool with: {video_path}")
            
            result = await session.call_tool(
                "get_video_info",
                {"video_path": video_path}
            )
            
            # Parse and display result
            info = json.loads(result.content[0].text)
            print("\nVideo Information:")
            print("=" * 50)
            print(f"Path: {info['video_path']}")
            print(f"Resolution: {info['width']}x{info['height']}")
            print(f"FPS: {info['fps']}")
            print(f"Total Frames: {info['total_frames']}")
            print(f"Duration: {info['duration_formatted']} ({info['duration_seconds']:.2f}s)")
            print("=" * 50)


if __name__ == "__main__":
    asyncio.run(test_custom_tool())

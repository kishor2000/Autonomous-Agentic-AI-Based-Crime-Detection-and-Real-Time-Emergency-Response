"""
MCP Server for video analysis pipeline.
Exposes frame extraction and VLM tools.
"""
import asyncio
import json
from mcp.server import Server
from mcp.server.stdio import stdio_server
from mcp.types import Tool, TextContent
from typing import List, Optional

from frame_extraction import FrameExtractor
from vlm_module import VLMProcessor


# Lazy initialization
_frame_extractor: Optional[FrameExtractor] = None
_vlm_processor: Optional[VLMProcessor] = None


def get_frame_extractor() -> FrameExtractor:
    global _frame_extractor
    if _frame_extractor is None:
        _frame_extractor = FrameExtractor()
    return _frame_extractor


def get_vlm_processor() -> VLMProcessor:
    global _vlm_processor
    if _vlm_processor is None:
        _vlm_processor = VLMProcessor()
    return _vlm_processor


app = Server("video-analysis-server")


@app.list_tools()
async def list_tools() -> List[Tool]:
    return [
        Tool(
            name="extract_frames",
            description="Extract top K frames from a video based on anomaly detection scores.",
            inputSchema={
                "type": "object",
                "properties": {
                    "video_path": {"type": "string"},
                    "k": {"type": "integer", "default": 5},
                    "sample_rate_sec": {"type": "number", "default": 0.5}
                },
                "required": ["video_path"]
            }
        ),
        Tool(
            name="describe_frames",
            description="Generate detailed descriptions for frames using VLM.",
            inputSchema={
                "type": "object",
                "properties": {
                    "frames": {"type": "array"},
                    "prompt": {"type": "string"}
                },
                "required": ["frames"]
            }
        )
    ]


@app.call_tool()
async def call_tool(name: str, arguments: dict) -> List[TextContent]:
    try:
        if name == "extract_frames":
            video_path = arguments["video_path"]
            k = arguments.get("k", 5)
            sample_rate_sec = arguments.get("sample_rate_sec", 0.5)

            extractor = get_frame_extractor()
            result = extractor.extract_frames(
                video_path=video_path,
                k=k,
                sample_rate_sec=sample_rate_sec
            )

            # Always return compact JSON (no indent!)
            return [TextContent(type="text", text=json.dumps(result))]

        elif name == "describe_frames":
            frames = arguments["frames"]
            prompt = arguments.get("prompt")

            vlm = get_vlm_processor()
            descriptions = vlm.describe_frames(frames, prompt)

            # Ensure we always return valid JSON list
            if not isinstance(descriptions, list):
                descriptions = [{"error": "VLM returned invalid data", "raw": str(descriptions)}]

            return [TextContent(type="text", text=json.dumps(descriptions))]

        else:
            return [TextContent(type="text", text=json.dumps({"error": f"Unknown tool: {name}"}))]

    except Exception as e:
        import traceback
        error_msg = f"Tool {name} failed: {str(e)}\n{traceback.format_exc()}"
        print(error_msg)  # This will appear in your server terminal
        return [TextContent(type="text", text=json.dumps({"error": str(e), "traceback": error_msg}))]


async def main():
    async with stdio_server() as (read_stream, write_stream):
        await app.run(read_stream, write_stream, app.create_initialization_options())


if __name__ == "__main__":
    import sys
    sys.stderr.write("MCP Video Analysis Server STARTED\n")
    sys.stderr.flush()
    asyncio.run(main())
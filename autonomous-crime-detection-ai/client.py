"""
MCP Client for video analysis pipeline.
Uses Ollama LLM to make decisions based on frame descriptions.
"""
import asyncio
import json
import sys
import os
from pathlib import Path
from typing import Dict, List

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from langchain_ollama import ChatOllama
from langchain_core.messages import HumanMessage, SystemMessage


class VideoAnalysisClient:
    """Client for video analysis using MCP tools and Ollama LLM."""

    def __init__(
        self,
        mcp_server_command: List[str],
        ollama_model: str = "llama3.2",
        temperature: float = 0.7
    ):
        # Resolve full path to server script
        script_path = Path(mcp_server_command[-1])
        if not script_path.is_absolute():
            script_path = Path(__file__).parent / script_path

        if not script_path.exists():
            raise FileNotFoundError(f"MCP server script not found: {script_path}")

        full_command = ["python", str(script_path.resolve())]

        self.server_params = StdioServerParameters(
            command=full_command[0],
            args=full_command[1:]
        )
        self.ollama_model = ChatOllama(
            model=ollama_model,
            temperature=temperature
        )
        self.ollama_model_name = ollama_model

    async def analyze_video(
        self,
        video_path: str,
        k_frames: int = 5,
        decision_prompt: str = None
    ) -> Dict:
        video_path = str(Path(video_path).resolve())

        async with stdio_client(self.server_params) as (read, write):
            async with ClientSession(read, write) as session:
                await session.initialize()
                print("MCP server connected and initialized.")

                # Step 1: Extract frames
                print(f"Step 1: Extracting top {k_frames} frames...")
                extract_result = await session.call_tool(
                    "extract_frames",
                    {
                        "video_path": video_path,
                        "k": k_frames,
                        "sample_rate_sec": 0.5
                    }
                )
                frames_data = json.loads(extract_result.content[0].text)
                frames = frames_data["frames"]
                print(f"Extracted {len(frames)} frames")

                # Step 2: Describe frames
                print("Step 2: Describing frames with VLM...")
                describe_result = await session.call_tool(
                    "describe_frames",
                    {"frames": frames}
                )
                described_frames = json.loads(describe_result.content[0].text)
                print(f"Described {len(described_frames)} frames")

                # Step 3: Make decision with Ollama
                print("Step 3: Making decision with Ollama LLM...")
                decision = await self._make_decision(described_frames, decision_prompt)

                return {
                    "video_path": video_path,
                    "frames": described_frames,
                    "decision": decision,
                    "summary": {
                        "frames_extracted": len(frames),
                        "frames_described": len(described_frames),
                        "decision_made": True
                    }
                }

    async def _make_decision(self, described_frames: List[Dict], custom_prompt: str = None) -> Dict:
        context_parts = []
        # described_frames may sometimes contain plain strings (VLM outputs) or dicts.
        # Be defensive: accept list of dicts, list of JSON strings, or list of plain strings.
        if not isinstance(described_frames, list):
            # If server returned an error object or single dict, try to handle gracefully
            try:
                described_frames = list(described_frames)
            except Exception:
                described_frames = [described_frames]

        for i, frame in enumerate(described_frames):
            # Normalize frame to dict
            frame_obj = None
            if isinstance(frame, dict):
                frame_obj = frame
            elif isinstance(frame, str):
                # Try to parse a JSON string first
                try:
                    parsed = json.loads(frame)
                    if isinstance(parsed, dict):
                        frame_obj = parsed
                    else:
                        # It's a primitive or list; treat as description text
                        frame_obj = {"description": frame}
                except Exception:
                    frame_obj = {"description": frame}
            else:
                # Unknown type (e.g., list, int) — coerce to string
                try:
                    frame_obj = dict(frame)
                except Exception:
                    frame_obj = {"description": str(frame)}

            score = frame_obj.get('score', 0.0)
            timestamp = frame_obj.get('timestamp', 0.0)
            desc = frame_obj.get('description', 'No description')
            # If description is not a string, convert to pretty JSON
            if not isinstance(desc, str):
                try:
                    desc = json.dumps(desc, ensure_ascii=False)
                except Exception:
                    desc = str(desc)

            context_parts.append(
                f"Frame {i+1} (Score: {float(score):.3f}, Time: {float(timestamp):.1f}s):\n{desc}\n"
            )
        context = "\n".join(context_parts)

        if custom_prompt is None:
            system_prompt = """You are a professional security video analyst. Analyze the frame descriptions and determine:

1. What incident is happening (e.g., bag snatching, fight, fall, fire, theft, normal, etc.)
2. Which department to alert: Security, Police, Medical, Fire, Maintenance, or None
3. Priority: Low, Medium, High, Critical
4. Recommended immediate actions

Return a valid JSON object with keys:
{
  "incident_type": "...",
  "department": "...",
  "priority": "High",
  "actions": ["call police", "dispatch guard"],
  "reasoning": "detailed explanation"
}"""
            user_prompt = f"Analyze these video frames:\n\n{context}\nReturn only valid JSON."
        else:
            system_prompt = "You are an AI assistant."
            user_prompt = f"{custom_prompt}\n\nFrames:\n{context}"

        messages = [
            SystemMessage(content=system_prompt),
            HumanMessage(content=user_prompt)
        ]

        response = self.ollama_model.invoke(messages)
        text = response.content.strip()

        # Extract JSON from ```json ... ``` or plain text
        if "```json" in text:
            start = text.find("```json") + 7
            end = text.find("```", start)
            json_text = text[start:end].strip()
        elif "```" in text:
            start = text.find("```") + 3
            end = text.find("```", start)
            json_text = text[start:end].strip()
        else:
            json_text = text

        try:
            decision = json.loads(json_text)
        except json.JSONDecodeError as e:
            print("JSON parsing failed, returning raw response.")
            decision = {
                "raw_response": text,
                "parsing_error": str(e),
                "format": "text"
            }

        return decision


async def main():
    if len(sys.argv) < 2:
        print("Usage: python client.py <video_path> [ollama_model]")
        print("Example: python client.py snatching.mp4 llama3.2")
        sys.exit(1)

    video_path = sys.argv[1]
    ollama_model = sys.argv[2] if len(sys.argv) > 2 else "llama3.2"

    if not os.path.exists(video_path):
        print(f"Video file not found: {video_path}")
        sys.exit(1)

    # Correct path to your server script
    server_script = Path(__file__).parent / "server" / "mcp_server.py"
    if not server_script.exists():
        print(f"Server script not found: {server_script}")
        print("Make sure server/mcp_server.py exists and has no syntax errors!")
        sys.exit(1)

    client = VideoAnalysisClient(
        mcp_server_command=["python", str(server_script)],
        ollama_model=ollama_model
    )

    print(f"Analyzing video: {video_path}")
    print(f"Using Ollama model: {ollama_model}\n")

    try:
        result = await client.analyze_video(video_path, k_frames=5)
    except Exception as e:
        print(f"Analysis failed: {e}")
        import traceback
        traceback.print_exc()
        return

    print("\n" + "="*60)
    print("ANALYSIS COMPLETE")
    print("="*60)
    print(f"Frames extracted: {result['summary']['frames_extracted']}")
    print(f"Frames described: {result['summary']['frames_described']}")
    print("\nFINAL DECISION:")
    print(json.dumps(result["decision"], indent=2))

    output_file = f"analysis_{Path(video_path).stem}.json"
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    print(f"\nFull result saved to: {output_file}")


if __name__ == "__main__":
    asyncio.run(main())
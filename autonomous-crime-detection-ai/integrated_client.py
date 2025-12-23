"""
Integrated Client: Video Analysis + Telegram Bot
================================================

This client orchestrates:
1. MCP Server for video analysis (frame extraction, VLM, LLM decision)
2. Telegram Server for sending alerts and receiving officer questions
3. Chat loop to answer officer questions based on video analysis

Flow:
  Video → MCP Analysis → Incident Decision
                              ↓
                         Telegram Alert
                              ↓
                         Listen for Questions
                              ↓
                         Answer using Video Context
                              ↓
                         Loop until closed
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


class IntegratedVideoAnalysisBot:
    """Combines video analysis with Telegram bot for incident response."""

    def __init__(
        self,
        mcp_server_path: str,
        telegram_server_path: str,
        ollama_model: str = "llama3.2",
        temperature: float = 0.7
    ):
        """Initialize the integrated bot with paths to both servers."""
        self.mcp_server_path = Path(mcp_server_path).resolve()
        self.telegram_server_path = Path(telegram_server_path).resolve()
        
        if not self.mcp_server_path.exists():
            raise FileNotFoundError(
                f"MCP server not found: {self.mcp_server_path}\n"
                f"Please ensure the server file exists at the specified path."
            )
        if not self.telegram_server_path.exists():
            raise FileNotFoundError(
                f"Telegram server not found: {self.telegram_server_path}\n"
                f"Please ensure the Telegram server file exists at the specified path."
            )
        
        # Ensure Telegram environment variables are set (load from bashrc if needed)
        self._ensure_telegram_env()
        
        self.ollama_model = ChatOllama(model=ollama_model, temperature=temperature)
        self.ollama_model_name = ollama_model
    
    def _ensure_telegram_env(self):
        """Ensure Telegram environment variables are set, loading from bashrc if needed."""
        bot_token = os.environ.get("TELEGRAM_BOT_TOKEN")
        chat_id = os.environ.get("TELEGRAM_POLICE_CHAT_ID")
        
        if not bot_token or not chat_id:
            # Try to load from bashrc
            bashrc_path = Path.home() / ".bashrc"
            if bashrc_path.exists():
                try:
                    with open(bashrc_path, 'r') as f:
                        content = f.read()
                        # Extract values using simple parsing
                        import re
                        token_match = re.search(r'export TELEGRAM_BOT_TOKEN="([^"]+)"', content)
                        chat_match = re.search(r'export TELEGRAM_POLICE_CHAT_ID="([^"]+)"', content)
                        
                        if token_match and not bot_token:
                            os.environ["TELEGRAM_BOT_TOKEN"] = token_match.group(1)
                            bot_token = token_match.group(1)
                        if chat_match and not chat_id:
                            os.environ["TELEGRAM_POLICE_CHAT_ID"] = chat_match.group(1)
                            chat_id = chat_match.group(1)
                except Exception as e:
                    sys.stderr.write(f"[integrated_client] Warning: Could not load env vars from ~/.bashrc: {e}\n")
                    sys.stderr.flush()
        
        # If still not set, use hardcoded values as fallback
        if not os.environ.get("TELEGRAM_BOT_TOKEN"):
            os.environ["TELEGRAM_BOT_TOKEN"] = "8249036230:AAFH3g7QB5yt0egxqBLJDqDJFfoopwgYR3c"
        if not os.environ.get("TELEGRAM_POLICE_CHAT_ID"):
            os.environ["TELEGRAM_POLICE_CHAT_ID"] = "995869518"
        
        # Store values for passing to subprocess
        self._telegram_bot_token = os.environ.get("TELEGRAM_BOT_TOKEN")
        self._telegram_chat_id = os.environ.get("TELEGRAM_POLICE_CHAT_ID")
        
        # Debug output
        final_token = os.environ.get("TELEGRAM_BOT_TOKEN")
        final_chat = os.environ.get("TELEGRAM_POLICE_CHAT_ID")
        if final_token and final_chat:
            sys.stderr.write(f"[integrated_client] Telegram env vars loaded: Token={final_token[:15]}..., ChatID={final_chat}\n")
            sys.stderr.flush()

    async def analyze_and_alert(self, video_path: str) -> Dict:
        """
        STAGE 1: Analyze video and send alert to Telegram
        
        Flow:
        1. Extract frames from video
        2. Get VLM descriptions
        3. Make incident decision with LLM
        4. Send alert to Telegram
        5. Return analysis for chat loop context
        """
        print("\n" + "="*70)
        print("STAGE 1: VIDEO ANALYSIS & INCIDENT DETECTION")
        print("="*70)
        
        # Launch MCP server
        mcp_server_params = StdioServerParameters(
            command="python",
            args=[str(self.mcp_server_path)]
        )
        
        async with stdio_client(mcp_server_params) as (read, write):
            async with ClientSession(read, write) as session:
                await session.initialize()
                print("✓ MCP Server connected")

                # STEP 1: Extract frames
                print("\n📹 Extracting frames from video...")
                extract_result = await session.call_tool(
                    "extract_frames",
                    {
                        "video_path": video_path,
                        "k": 5,
                        "sample_rate_sec": 0.5
                    }
                )
                frames_data = json.loads(extract_result.content[0].text)
                frames = frames_data["frames"]
                print(f"✓ Extracted {len(frames)} frames")
                
                # Store original frames for later (they have image_base64)
                original_frames = frames.copy()

                # STEP 2: Describe frames
                print("\n🖼️  Describing frames with VLM...")
                describe_result = await session.call_tool(
                    "describe_frames",
                    {"frames": frames}
                )
                described_frames = json.loads(describe_result.content[0].text)
                print(f"✓ Described {len(described_frames)} frames")

                # STEP 3: Make decision
                print("\n🤖 Analyzing with LLM...")
                decision = await self._make_decision(described_frames)
                print(f"✓ Incident detected: {decision.get('incident_type', 'Unknown')}")
                print(f"✓ Priority: {decision.get('priority', 'Unknown')}")
                
        # STEP 4: Send alert to Telegram (with original frames for images)
        print("\n💬 Sending alert to Telegram...")
        alert_result = await self._send_telegram_alert(decision, described_frames, original_frames)
        print(f"✓ {alert_result}")
        
        return {
            "video_path": video_path,
            "frames": described_frames,
            "decision": decision,
            "analysis_timestamp": "2025-12-10"
        }

    async def chat_with_police(self, analysis: Dict) -> None:
        """
        STAGE 2: Chat loop with police officer
        
        Flow:
        1. Poll Telegram for officer messages
        2. Use frame descriptions + LLM to answer questions
        3. Send answers back to Telegram
        4. Loop until conversation ends
        """
        print("\n" + "="*70)
        print("STAGE 2: CHAT LOOP WITH POLICE OFFICER")
        print("="*70)
        
        # Build initial context for LLM (used for both dry-run and telegram mode)
        frames_context = analysis["frames"]
        decision_context = analysis["decision"]
        
        # Normalize frames to dicts (handle strings, dicts, etc.)
        normalized_frames = []
        for f in frames_context:
            if isinstance(f, dict):
                normalized_frames.append(f)
            elif isinstance(f, str):
                try:
                    parsed = json.loads(f)
                    if isinstance(parsed, dict):
                        normalized_frames.append(parsed)
                    else:
                        normalized_frames.append({"description": f, "score": 0.0, "timestamp": 0.0})
                except Exception:
                    normalized_frames.append({"description": f, "score": 0.0, "timestamp": 0.0})
            else:
                normalized_frames.append({"description": str(f), "score": 0.0, "timestamp": 0.0})
        
        frame_descriptions = "\n".join([
            f"Frame {i+1} (Score: {f.get('score', 0):.3f}, Time: {f.get('timestamp', 0):.1f}s):\n"
            f"{f.get('description', 'No description')}"
            for i, f in enumerate(normalized_frames)
        ])

        system_prompt = f"""You are a helpful AI assistant analyzing CCTV footage for police.
    You have analyzed video frames and detected the following incident:

    INCIDENT TYPE: {decision_context.get('incident_type', 'Unknown')}
    PRIORITY: {decision_context.get('priority', 'Unknown')}
    DEPARTMENT: {decision_context.get('department', 'Unknown')}
    REASONING: {decision_context.get('reasoning', 'No reasoning provided')}

    FRAME DESCRIPTIONS (context for answering questions):
    {frame_descriptions}

    Answer police officer questions based on the frame analysis above.
    Be specific and reference details from the frames when applicable.
    If you cannot determine something from the frames, say so clearly."""

        # If Telegram env vars are not set, enter a local interactive console mode
        bot_token = os.environ.get("TELEGRAM_BOT_TOKEN")
        chat_id = os.environ.get("TELEGRAM_POLICE_CHAT_ID")
        TELEGRAM_CONFIGURED = bool(bot_token and chat_id)
        
        # Debug output
        if not TELEGRAM_CONFIGURED:
            sys.stderr.write(f"[integrated_client] DEBUG: Bot token present: {bool(bot_token)}, Chat ID present: {bool(chat_id)}\n")
            sys.stderr.flush()
        
        if not TELEGRAM_CONFIGURED:
            print("\n[DRY-RUN] Telegram not configured — entering local interactive chat mode.")
            print("Type questions and press Enter. Type 'exit' to quit.")
            # Interactive console loop (synchronous input) — run until user exits
            while True:
                try:
                    police_msg = input("Officer question> ")
                    if not police_msg:
                        continue
                    if police_msg.strip().lower() == "exit":
                        print("Exiting local chat loop.")
                        break

                    # Generate answer using LLM
                    messages = [
                        SystemMessage(content=system_prompt),
                        HumanMessage(content=police_msg)
                    ]
                    response = self.ollama_model.invoke(messages)
                    bot_answer = response.content.strip()
                    print(f"Bot: {bot_answer}\n")

                except KeyboardInterrupt:
                    print("\nInterrupted — exiting chat loop.")
                    break
            return

        # Launch Telegram server
        telegram_server_params = StdioServerParameters(
            command="python",
            args=[str(self.telegram_server_path)]
        )
        frames_context = analysis["frames"]
        decision_context = analysis["decision"]
        
        # Normalize frames to dicts (handle strings, dicts, etc.)
        normalized_frames = []
        for f in frames_context:
            if isinstance(f, dict):
                normalized_frames.append(f)
            elif isinstance(f, str):
                try:
                    parsed = json.loads(f)
                    if isinstance(parsed, dict):
                        normalized_frames.append(parsed)
                    else:
                        normalized_frames.append({"description": f, "score": 0.0, "timestamp": 0.0})
                except Exception:
                    normalized_frames.append({"description": f, "score": 0.0, "timestamp": 0.0})
            else:
                normalized_frames.append({"description": str(f), "score": 0.0, "timestamp": 0.0})
        
        # Build initial context for LLM
        frame_descriptions = "\n".join([
            f"Frame {i+1} (Score: {f.get('score', 0):.3f}, Time: {f.get('timestamp', 0):.1f}s):\n"
            f"{f.get('description', 'No description')}"
            for i, f in enumerate(normalized_frames)
        ])
        
        system_prompt = f"""You are a helpful AI assistant analyzing CCTV footage for police.
You have analyzed video frames and detected the following incident:

INCIDENT TYPE: {decision_context.get('incident_type', 'Unknown')}
PRIORITY: {decision_context.get('priority', 'Unknown')}
DEPARTMENT: {decision_context.get('department', 'Unknown')}
REASONING: {decision_context.get('reasoning', 'No reasoning provided')}

FRAME DESCRIPTIONS (context for answering questions):
{frame_descriptions}

Answer police officer questions based on the frame analysis above.
Be specific and reference details from the frames when applicable.
If you cannot determine something from the frames, say so clearly."""
        
        print("\n💬 Starting chat loop. Listening for officer messages...")
        print("(Type 'exit' to end conversation)\n")
        
        try:
        async with stdio_client(telegram_server_params) as (read, write):
            async with ClientSession(read, write) as session:
                await session.initialize()
                print("✓ Telegram Server connected\n")
                
                conversation_count = 0
                
                while True:
                    try:
                        # STEP 1: Listen for police message
                        print("👂 Listening for officer messages...")
                        listen_result = await session.call_tool(
                            "listen_for_police_instructions",
                            {}
                        )
                            if not listen_result.content:
                                print("⚠️  No content in response, waiting...")
                                await asyncio.sleep(5)
                                continue
                        police_msg = listen_result.content[0].text
                        
                        # Check if got real message
                        if "No new" not in police_msg and "Error" not in police_msg:
                            print(f"\n👮 Officer: {police_msg}")
                            
                            # STEP 2: Generate answer using LLM
                            print("🤔 Thinking...", end=" ", flush=True)
                            messages = [
                                SystemMessage(content=system_prompt),
                                HumanMessage(content=police_msg)
                            ]
                            
                            response = self.ollama_model.invoke(messages)
                            bot_answer = response.content.strip()
                            print("✓")
                            
                            # STEP 3: Send answer back
                            print(f"🤖 Bot: {bot_answer}\n")
                            await session.call_tool(
                                "notify_police",
                                {"incident_report": f"🤖 Bot Response:\n{bot_answer}"}
                            )
                            
                            conversation_count += 1
                            print(f"[Message {conversation_count} sent]\n")
                        else:
                            # No message yet
                            print("  ⏳ Waiting... (checking again in 5s)")
                            await asyncio.sleep(5)
                            continue
                        
                        # Brief delay before next poll
                        await asyncio.sleep(2)
                        
                    except KeyboardInterrupt:
                        print("\n\n⏹️  Chat loop interrupted by user.")
                        break
                    except Exception as e:
                            import traceback
                        print(f"\n⚠️  Error in chat loop: {e}")
                            sys.stderr.write(f"[integrated_client] Chat loop error: {e}\n{traceback.format_exc()}\n")
                            sys.stderr.flush()
                        await asyncio.sleep(5)
                        continue
        except Exception as e:
            import traceback
            error_msg = f"Failed to connect to Telegram server: {e}\n{traceback.format_exc()}"
            print(f"\n❌ {error_msg}")
            sys.stderr.write(f"[integrated_client] Telegram connection error: {error_msg}\n")
            sys.stderr.flush()
            raise

    async def _make_decision(self, described_frames: List[Dict]) -> Dict:
        """Analyze frame descriptions and make incident decision."""
        context_parts = []
        for i, frame in enumerate(described_frames):
            if isinstance(frame, dict):
                score = frame.get('score', 0.0)
                timestamp = frame.get('timestamp', 0.0)
                desc = frame.get('description', 'No description')
            else:
                # Handle string frames
                score = 0.0
                timestamp = 0.0
                desc = str(frame)
            
            context_parts.append(
                f"Frame {i+1} (Score: {float(score):.3f}, Time: {float(timestamp):.1f}s):\n{desc}\n"
            )
        
        context = "\n".join(context_parts)
        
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
  "actions": ["action1", "action2"],
  "reasoning": "detailed explanation"
}"""
        
        user_prompt = f"Analyze these video frames:\n\n{context}\nReturn only valid JSON."
        
        messages = [
            SystemMessage(content=system_prompt),
            HumanMessage(content=user_prompt)
        ]
        
        response = self.ollama_model.invoke(messages)
        text = response.content.strip()
        
        # Extract JSON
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
        except json.JSONDecodeError:
            decision = {
                "incident_type": "unknown",
                "department": "Security",
                "priority": "Low",
                "actions": ["review_footage"],
                "reasoning": "Could not parse LLM response"
            }
        
        return decision

    def _infer_scene(self, described_frames: List[Dict]) -> Dict:
        """Infer whether the scene is indoor or outdoor and produce a short scene summary.

        This is a lightweight heuristic that scans the VLM descriptions for keywords.
        Returns a dict: {"scene_type": "Indoor|Outdoor|Unknown", "reason": "..."}
        """
        text = " \n ".join(
            f.get("description", "") if isinstance(f, dict) else str(f)
            for f in described_frames
        ).lower()

        outdoor_keywords = ["street", "road", "outdoor", "outside", "park", "parking", "alley", "sidewalk", "driveway"]
        indoor_keywords = ["indoor", "inside", "room", "kitchen", "store", "shop", "mall", "office", "corridor", "hall"]

        outdoor_hits = sum(1 for k in outdoor_keywords if k in text)
        indoor_hits = sum(1 for k in indoor_keywords if k in text)

        if outdoor_hits > indoor_hits and outdoor_hits >= 1:
            scene = "Outdoor"
        elif indoor_hits > outdoor_hits and indoor_hits >= 1:
            scene = "Indoor"
        else:
            scene = "Unknown"

        # Build reason: list matched keywords
        matched = [k for k in outdoor_keywords + indoor_keywords if k in text]
        reason = "Matched keywords: " + ", ".join(matched) if matched else "No clear keywords found"

        return {"scene_type": scene, "reason": reason}

    async def _send_telegram_alert(self, decision: Dict, described_frames: List[Dict], original_frames: List[Dict] = None) -> str:
        """Send formatted alert to Telegram with incident details."""
        # Debug: Check environment variables
        bot_token = os.environ.get("TELEGRAM_BOT_TOKEN")
        chat_id = os.environ.get("TELEGRAM_POLICE_CHAT_ID")
        
        # If Telegram environment variables are not set, perform a dry-run and do not spawn the telegram server.
        if not (bot_token and chat_id):
            sys.stderr.write(f"[integrated_client] DEBUG: Bot token present: {bool(bot_token)}, Chat ID present: {bool(chat_id)}\n")
            sys.stderr.flush()
            # Format alert message for logging
            alert_text = (
                f"🚨 INCIDENT DETECTED 🚨\n"
                f"Type: {decision.get('incident_type', 'Unknown').upper()}\n"
                f"Priority: {decision.get('priority', 'Unknown').upper()}\n"
                f"Department: {decision.get('department', 'Unknown')}\n\n"
                f"Reasoning:\n{decision.get('reasoning', 'No details available')}\n\n"
                f"Recommended Actions:\n" + "\n".join(f"• {a}" for a in decision.get('actions', ['Review footage'])) + "\n\n"
                f"Frames Analyzed: {len(described_frames)}\n"
            )
            # Log to stderr to avoid interfering with MCP stdout
            sys.stderr.write(f"[integrated_client][DRY-RUN] Telegram alert:\n{alert_text}\n")
            sys.stderr.flush()
            return "(DRY-RUN) Alert logged to stderr"

        # Otherwise, spawn telegram server and notify
        # Use wrapper script that ensures environment variables are set
        wrapper_path = self.telegram_server_path.parent / "server_wrapper.py"
        if wrapper_path.exists():
            server_script = wrapper_path
        else:
            server_script = self.telegram_server_path
        
        telegram_server_params = StdioServerParameters(
            command="python",
            args=[str(server_script)]
        )

        # Format alert message
        alert_text = f"""🚨 **INCIDENT DETECTED** 🚨

**Type:** {decision.get('incident_type', 'Unknown').upper()}
**Priority:** {decision.get('priority', 'Unknown').upper()}
**Department:** {decision.get('department', 'Unknown')}

**Reasoning:**
{decision.get('reasoning', 'No details available')}

**Recommended Actions:**
{chr(10).join(f"• {action}" for action in decision.get('actions', ['Review footage']))}

**Frames Analyzed:** {len(described_frames)}
**Detection Time:** 2025-12-10

---
Awaiting officer questions..."""

        # Debug output
        sys.stderr.write(f"[integrated_client] Sending Telegram alert...\n")
        sys.stderr.write(f"[integrated_client] Bot token: {bot_token[:20] if bot_token else 'None'}...\n")
        sys.stderr.write(f"[integrated_client] Chat ID: {chat_id}\n")
        sys.stderr.flush()

        try:
            # Wrap in timeout to avoid indefinite hang (compatible with Python 3.10+)
                async with stdio_client(telegram_server_params) as (read, write):
                    async with ClientSession(read, write) as session:
                        await session.initialize()
                    sys.stderr.write("[integrated_client] Telegram server connected, sending alert...\n")
                    sys.stderr.flush()

                    # Prepare frames with image data and descriptions
                    frames_to_send = []
                    if original_frames:
                        # Merge original frames (with image data) with descriptions
                        for i, orig_frame in enumerate(original_frames[:5]):  # Limit to 5 frames
                            frame_to_send = orig_frame.copy()  # Start with original (has image_base64)
                            # Add description if available
                            if i < len(described_frames):
                                desc_frame = described_frames[i]
                                if isinstance(desc_frame, dict):
                                    frame_to_send["description"] = desc_frame.get("description", "")
                                else:
                                    frame_to_send["description"] = str(desc_frame)
                            frames_to_send.append(frame_to_send)
                    
                    # Prepare arguments
                    notify_args = {"incident_report": alert_text}
                    if frames_to_send:
                        notify_args["frames"] = frames_to_send
                        sys.stderr.write(f"[integrated_client] Including {len(frames_to_send)} frames with alert\n")
                        sys.stderr.flush()
                    
                    result = await asyncio.wait_for(
                        session.call_tool(
                            "notify_police",
                            notify_args
                        ),
                        timeout=60.0  # Increased timeout for image uploads
                    )
                    
                    # Debug: Check result
                    result_text = result.content[0].text if result.content else "No response"
                    sys.stderr.write(f"[integrated_client] Telegram server response: {result_text}\n")
                    sys.stderr.flush()
                    
                    if "Failed" in result_text or "Error" in result_text:
                        return f"❌ {result_text}"
                        return "✅ Alert sent to Police Telegram chat"
        except asyncio.TimeoutError:
            sys.stderr.write("[integrated_client] Telegram send timed out after 30s\n")
            sys.stderr.flush()
            return "❌ Telegram send timed out"
        except Exception as e:
            sys.stderr.write(f"[integrated_client] Error sending Telegram alert: {e}\n")
            sys.stderr.flush()
            return f"❌ Telegram send failed: {e}"


async def main():
    """Main entry point."""
    if len(sys.argv) < 2:
        print("Usage: python integrated_client.py <video_path> [ollama_model]")
        print("Example: python integrated_client.py snatching.mp4 llama3.2")
        sys.exit(1)
    
    video_path = sys.argv[1]
    ollama_model = sys.argv[2] if len(sys.argv) > 2 else "llama3.2"
    
    # Verify video exists
    if not os.path.exists(video_path):
        print(f"❌ Video file not found: {video_path}")
        sys.exit(1)
    
    # Setup paths
    current_dir = Path(__file__).parent
    mcp_server_path = current_dir / "server" / "mcp_server.py"
    # use stdio-based telegram server implementation we added
    telegram_server_path = current_dir / "telegram" / "server_mcp_stdio.py"
    
    # Create bot
    bot = IntegratedVideoAnalysisBot(
        mcp_server_path=str(mcp_server_path),
        telegram_server_path=str(telegram_server_path),
        ollama_model=ollama_model
    )
    
    print("\n" + "="*70)
    print("🚀 INTEGRATED VIDEO ANALYSIS + TELEGRAM BOT")
    print("="*70)
    print(f"Video: {video_path}")
    print(f"Model: {ollama_model}\n")
    
    try:
        # STAGE 1: Analyze video and send alert
        analysis = await bot.analyze_and_alert(video_path)
        
        # STAGE 2: Chat loop with police
        await bot.chat_with_police(analysis)
        
        print("\n" + "="*70)
        print("✓ SESSION COMPLETE")
        print("="*70)
        
    except KeyboardInterrupt:
        print("\n\n❌ Session cancelled by user")
        sys.exit(1)
    except Exception as e:
        print(f"\n❌ Fatal error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    asyncio.run(main())

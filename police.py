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
        # Police token fallback
        if not os.environ.get("TELEGRAM_POLICE_BOT_TOKEN"):
            os.environ["TELEGRAM_POLICE_BOT_TOKEN"] = "8249036230:AAFH3g7QB5yt0egxqBLJDqDJFfoopwgYR3c"
        if not os.environ.get("TELEGRAM_POLICE_CHAT_ID"):
            os.environ["TELEGRAM_POLICE_CHAT_ID"] = "995869518"
        
        # Ambulance token fallback (keep existing token)
        if not os.environ.get("TELEGRAM_AMBULANCE_BOT_TOKEN"):
            os.environ["TELEGRAM_AMBULANCE_BOT_TOKEN"] = "8388899553:AAE5ZxiisKjee-FrVYDrG8uHFRiNmp5NKas"
        
        # For backward compatibility, set TELEGRAM_BOT_TOKEN to police token if not set
        if not os.environ.get("TELEGRAM_BOT_TOKEN"):
            os.environ["TELEGRAM_BOT_TOKEN"] = os.environ.get("TELEGRAM_POLICE_BOT_TOKEN", "8249036230:AAFH3g7QB5yt0egxqBLJDqDJFfoopwgYR3c")
        
        # Store values for passing to subprocess
        self._telegram_bot_token = os.environ.get("TELEGRAM_BOT_TOKEN")
        self._telegram_chat_id = os.environ.get("TELEGRAM_POLICE_CHAT_ID")
        
        # Debug output
        police_token = os.environ.get("TELEGRAM_POLICE_BOT_TOKEN")
        police_chat = os.environ.get("TELEGRAM_POLICE_CHAT_ID")
        ambulance_token = os.environ.get("TELEGRAM_AMBULANCE_BOT_TOKEN")
        ambulance_chat = os.environ.get("TELEGRAM_AMBULANCE_CHAT_ID")
        
        if police_token and police_chat:
            sys.stderr.write(f"[integrated_client] Police Telegram configured: Token={police_token[:15]}..., ChatID={police_chat}\n")
            sys.stderr.flush()
        if ambulance_token and ambulance_chat:
            sys.stderr.write(f"[integrated_client] Ambulance Telegram configured: Token={ambulance_token[:15]}..., ChatID={ambulance_chat}\n")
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
                services = decision.get("notify", ["police"])
                print(f"✓ Incident detected: {decision.get('incident_type', 'Unknown')}")
                print(f"✓ Priority: {decision.get('priority', 'Unknown')}")
                print(f"✓ Alerting services: {', '.join(services)}")
                
        # STEP 4: Send alerts to requested services (with original frames for images)
        print("\n💬 Sending alerts to services...")
        alert_results = await self._send_alerts_to_services(decision, described_frames, original_frames)
        for service, status in alert_results.items():
            print(f"✓ {service.upper()}: {status}")
        
        return {
            "video_path": video_path,
            "frames": described_frames,
            "decision": decision,
            "analysis_timestamp": "2025-12-10"
        }

    async def chat_with_police(self, analysis: Dict) -> None:
        """
        STAGE 2: Chat loop with notified services (police, ambulance, etc.)
        
        Flow:
        1. Poll Telegram for messages from all notified services
        2. Use frame descriptions + LLM to answer questions
        3. Send answers back to the correct Telegram chat
        4. Loop until conversation ends
        """
        print("\n" + "="*70)
        print("STAGE 2: CHAT LOOP WITH NOTIFIED SERVICES")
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
    REASONING: {decision_context.get('reasoning', 'No reasoning provided')}
    
    FRAME DESCRIPTIONS (context for answering questions):
    {frame_descriptions}
    
    Answer police officer questions based on the frame analysis above.
    Be specific and reference details from the frames when applicable.
    If you cannot determine something from the frames, say so clearly."""

        # Get notified services from decision
        notified_services = decision_context.get('notify', ['police'])
        
        # Check which services have Telegram configured
        service_configs = {}
        for service in notified_services:
            if service.lower() == "police":
                token = os.environ.get("TELEGRAM_POLICE_BOT_TOKEN") or os.environ.get("TELEGRAM_BOT_TOKEN")
                chat_id = os.environ.get("TELEGRAM_POLICE_CHAT_ID")
                if token and chat_id:
                    service_configs["police"] = {"token": token, "chat_id": chat_id}
            elif service.lower() == "ambulance":
                token = os.environ.get("TELEGRAM_AMBULANCE_BOT_TOKEN") or os.environ.get("TELEGRAM_BOT_TOKEN")
                chat_id = os.environ.get("TELEGRAM_AMBULANCE_CHAT_ID")
                if token and chat_id:
                    service_configs["ambulance"] = {"token": token, "chat_id": chat_id}
        
        TELEGRAM_CONFIGURED = len(service_configs) > 0
        
        # Debug output
        if not TELEGRAM_CONFIGURED:
            sys.stderr.write(f"[integrated_client] DEBUG: No Telegram services configured for {notified_services}\n")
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

        # Launch Telegram server for the first configured service (we'll handle multiple services in the loop)
        # Use police as default, or first available service
        primary_service = "police" if "police" in service_configs else list(service_configs.keys())[0]
        primary_config = service_configs[primary_service]
        
        # Create environment with primary service token
        env = os.environ.copy()
        env["TELEGRAM_BOT_TOKEN"] = primary_config["token"]
        env["TELEGRAM_POLICE_CHAT_ID"] = service_configs.get("police", {}).get("chat_id", "")
        env["TELEGRAM_AMBULANCE_CHAT_ID"] = service_configs.get("ambulance", {}).get("chat_id", "")
        
        telegram_server_params = StdioServerParameters(
            command="python",
            args=[str(self.telegram_server_path)],
            env=env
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
        
        system_prompt = f"""You are a helpful AI assistant analyzing CCTV footage for emergency services.
You have analyzed video frames and detected the following incident:

INCIDENT TYPE: {decision_context.get('incident_type', 'Unknown')}
PRIORITY: {decision_context.get('priority', 'Unknown')}
REASONING: {decision_context.get('reasoning', 'No reasoning provided')}

FRAME DESCRIPTIONS (context for answering questions):
{frame_descriptions}

Answer questions from emergency service personnel (police, ambulance, etc.) based on the frame analysis above.
Be specific and reference details from the frames when applicable.
If you cannot determine something from the frames, say so clearly."""
        
        print(f"\n💬 Starting chat loop. Listening for messages from: {', '.join(service_configs.keys())}...")
        print("(Type 'exit' to end conversation)\n")
        
        conversation_count = 0
        
        # Create persistent connections for each service
        service_sessions = {}
        for service_name, service_config in service_configs.items():
            try:
                env_copy = os.environ.copy()
                env_copy["TELEGRAM_BOT_TOKEN"] = service_config["token"]
                env_copy["TELEGRAM_POLICE_CHAT_ID"] = service_configs.get("police", {}).get("chat_id", "")
                env_copy["TELEGRAM_AMBULANCE_CHAT_ID"] = service_configs.get("ambulance", {}).get("chat_id", "")
                
                service_server_params = StdioServerParameters(
                    command="python",
                    args=[str(self.telegram_server_path)],
                    env=env_copy
                )
                # Store connection params - we'll create connections in the loop
                service_sessions[service_name] = {
                    "config": service_config,
                    "params": service_server_params
                }
            except Exception as e:
                sys.stderr.write(f"[integrated_client] Error setting up {service_name}: {e}\n")
                sys.stderr.flush()
        
        print("✓ Service connections configured\n")
        
        # Clear old messages for all services before starting chat loop
        print("🧹 Clearing old messages...")
        for service_name, session_info in service_sessions.items():
            try:
                service_config = session_info["config"]
                service_server_params = session_info["params"]
                
                async with stdio_client(service_server_params) as (read_svc, write_svc):
                    async with ClientSession(read_svc, write_svc) as session_svc:
                        await session_svc.initialize()
                        
                        # Clear history for this service
                        clear_result = await session_svc.call_tool(
                            "clear_telegram_history",
                            {"chat_id": service_config["chat_id"]}
                        )
                        if clear_result.content:
                            result_text = clear_result.content[0].text
                            print(f"  ✓ {service_name.upper()}: {result_text}")
                            
                            # Extract the last_update_id from the result if available
                            # Store it in the service config for later use
                            if "update_id" in result_text:
                                import re
                                match = re.search(r'update_id (\d+)', result_text)
                                if match:
                                    service_config["cleared_update_id"] = int(match.group(1))
                                    sys.stderr.write(f"[integrated_client] Stored cleared_update_id={service_config['cleared_update_id']} for {service_name}\n")
                                    sys.stderr.flush()
            except Exception as e:
                sys.stderr.write(f"[integrated_client] Error clearing {service_name} history: {e}\n")
                sys.stderr.flush()
        
        print("✓ Ready for new messages!\n")
        
        # Track the start time to ensure we only process messages sent after bot started
        import time
        bot_start_time = time.time()
        sys.stderr.write(f"[integrated_client] Bot started at {bot_start_time}, will only process messages sent after this time\n")
        sys.stderr.flush()
        
        while True:
            try:
                # Check each service for new messages
                message_found = False
                
                for service_name, session_info in service_sessions.items():
                    try:
                        service_config = session_info["config"]
                        service_server_params = session_info["params"]
                        
                        async with stdio_client(service_server_params) as (read_svc, write_svc):
                            async with ClientSession(read_svc, write_svc) as session_svc:
                                await session_svc.initialize()
                                
                                # Poll for messages with chat_id filter
                                # Pass the cleared update_id to ensure we only get new messages
                                poll_args = {"chat_id": service_config["chat_id"]}
                                if "cleared_update_id" in service_config:
                                    poll_args["min_update_id"] = service_config["cleared_update_id"]
                                
                                listen_result = await session_svc.call_tool(
                                    "listen_for_police_instructions",
                                    poll_args
                                )
                                
                                if listen_result.content:
                                    msg_text = listen_result.content[0].text
                                    
                                    sys.stderr.write(f"[integrated_client] Received from {service_name}: {msg_text[:100]}...\n")
                                    sys.stderr.flush()
                                    
                                    # Check if got real message (not "No new" or "Waiting")
                                    if "No new" not in msg_text and "Error" not in msg_text and "Waiting" not in msg_text and "yet" not in msg_text.lower():
                                        # Parse the message - extract just the message text
                                        lines = msg_text.split('\n')
                                        actual_message = '\n'.join([line.split(':', 1)[1].strip() if ':' in line and len(line.split(':', 1)) > 1 else line for line in lines])
                                        
                                        # Skip if message is empty
                                        if not actual_message.strip():
                                            continue
                                        
                                        print(f"\n👤 {service_name.upper()}: {actual_message}")
                                        
                                        # Generate answer using LLM
                                        print("🤔 Thinking...", end=" ", flush=True)
                                        messages = [
                                            SystemMessage(content=system_prompt),
                                            HumanMessage(content=actual_message)
                                        ]
                                        
                                        response = self.ollama_model.invoke(messages)
                                        bot_answer = response.content.strip()
                                        print("✓")
                                        
                                        # Send answer back to the correct service using the same session
                                        print(f"🤖 Bot: {bot_answer}\n")
                                        
                                        result = await session_svc.call_tool(
                                            "notify_police",
                                            {
                                                "incident_report": f"🤖 Bot Response:\n{bot_answer}",
                                                "chat_id": service_config["chat_id"],
                                                "service": service_name
                                            }
                                        )
                                        
                                        conversation_count += 1
                                        print(f"[Message {conversation_count} sent to {service_name.upper()}]\n")
                                        message_found = True
                                        
                                        # Small delay before checking next service
                                        await asyncio.sleep(1)
                                        break  # Processed a message, break service loop
                    
                    except Exception as e:
                        sys.stderr.write(f"[integrated_client] Error checking {service_name}: {e}\n")
                        sys.stderr.flush()
                        continue
                
                if not message_found:
                    print("  ⏳ Waiting... (checking again in 5s)")
                
                # Brief delay before next poll
                await asyncio.sleep(5)
                            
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
2. Which services to alert:
   - notify_police: for crimes, assaults, thefts, suspicious activities
   - notify_ambulance: for injuries, falls, medical emergencies
   - notify_fire: for fire, smoke, or burning
   - List multiple if needed (e.g., ["police", "ambulance"])
3. Priority: Low, Medium, High, Critical
4. Recommended immediate actions

Return a valid JSON object with keys:
{
  "incident_type": "...",
  "notify": ["police", "ambulance"],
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
            # Ensure notify array exists for backward compatibility
            if "notify" not in decision:
                dept = decision.get("department", "Security").lower()
                notify = []
                if "police" in dept or dept == "security":
                    notify.append("police")
                if "medical" in dept or "ambulance" in dept:
                    notify.append("ambulance")
                if "fire" in dept:
                    notify.append("fire")
                decision["notify"] = notify if notify else ["police"]
        except json.JSONDecodeError:
            decision = {
                "incident_type": "unknown",
                "notify": ["police"],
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

    async def _generate_service_reasoning(self, decision: Dict, described_frames: List[Dict], service_name: str) -> str:
        """Generate service-specific reasoning using LLM."""
        base_reasoning = decision.get('reasoning', 'No details available')
        incident_type = decision.get('incident_type', 'Unknown')
        
        if service_name == "police":
            prompt = f"""Based on this incident analysis, provide a POLICE-focused reasoning:

Incident Type: {incident_type}
Original Analysis: {base_reasoning}

Focus on: criminal activity, suspects, evidence, security concerns, law enforcement actions needed.
Keep it concise (2-3 sentences)."""
        
        elif service_name == "ambulance":
            prompt = f"""Based on this incident analysis, provide an AMBULANCE/MEDICAL-focused reasoning:

Incident Type: {incident_type}
Original Analysis: {base_reasoning}

Focus on: medical emergencies, injuries, health risks, medical assistance needed.
If this is NOT a medical emergency (e.g., theft, robbery without injury), mention that medical response may be needed as precaution or if injuries are discovered.
Keep it concise (2-3 sentences)."""
        
        else:
            return base_reasoning
        
        try:
            messages = [
                SystemMessage(content="You are a security analyst. Generate service-specific reasoning based on incident analysis."),
                HumanMessage(content=prompt)
            ]
            response = self.ollama_model.invoke(messages)
            return response.content.strip()
        except Exception as e:
            sys.stderr.write(f"[integrated_client] Error generating {service_name} reasoning: {e}\n")
            sys.stderr.flush()
            return base_reasoning

    async def _send_alerts_to_services(self, decision: Dict, described_frames: List[Dict], original_frames: List[Dict] = None) -> Dict[str, str]:
        """
        Send alerts to multiple services based on incident type (Police, Ambulance).
        Returns dict with service names as keys and status messages as values.
        """
        services_to_notify = decision.get('notify', ['police'])
        results = {}
        
        service_config = {
            'police': {
                'env_token': 'TELEGRAM_POLICE_BOT_TOKEN',
                'env_chat': 'TELEGRAM_POLICE_CHAT_ID',
                'prefix': '👮 POLICE ALERT'
            },
            'ambulance': {
                'env_token': 'TELEGRAM_AMBULANCE_BOT_TOKEN',
                'env_chat': 'TELEGRAM_AMBULANCE_CHAT_ID',
                'prefix': '🚑 AMBULANCE ALERT'
            }
        }
        
        for service in services_to_notify:
            if service.lower() not in service_config:
                results[service] = f"Unknown service: {service}"
                continue
            
            config = service_config[service.lower()]
            token_env = config['env_token']
            chat_env = config['env_chat']
            prefix = config['prefix']
            
            bot_token = os.environ.get(token_env)
            chat_id = os.environ.get(chat_env)
            
            if not (bot_token and chat_id):
                sys.stderr.write(f"[integrated_client] {service.upper()}: Env vars not set ({token_env}={bool(bot_token)}, {chat_env}={bool(chat_id)})\n")
                sys.stderr.flush()
                if not chat_id:
                    results[service] = f"(DRY-RUN) {service} chat ID not configured"
                    continue
            
            try:
                status = await self._send_telegram_alert(
                    decision=decision,
                    described_frames=described_frames,
                    original_frames=original_frames,
                    service_name=service.lower(),
                    chat_id=chat_id,
                    alert_prefix=prefix,
                    bot_token=bot_token
                )
                results[service] = status
            except Exception as e:
                results[service] = f"Error: {str(e)}"
                sys.stderr.write(f"[integrated_client] Error sending {service} alert: {e}\n")
                sys.stderr.flush()
        
        return results

    async def _send_telegram_alert(self, decision: Dict, described_frames: List[Dict], original_frames: List[Dict] = None, service_name: str = "police", chat_id: str = None, alert_prefix: str = "🚨 ALERT", bot_token: str = None) -> str:
        """Send formatted alert to Telegram with incident details."""
        # Get service-specific token
        if bot_token is None:
            if service_name == "police":
                bot_token = os.environ.get("TELEGRAM_POLICE_BOT_TOKEN") or os.environ.get("TELEGRAM_BOT_TOKEN")
            elif service_name == "ambulance":
                bot_token = os.environ.get("TELEGRAM_AMBULANCE_BOT_TOKEN") or os.environ.get("TELEGRAM_BOT_TOKEN")
            else:
                bot_token = os.environ.get("TELEGRAM_BOT_TOKEN")
        
        if chat_id is None:
            if service_name == "police":
                chat_id = os.environ.get("TELEGRAM_POLICE_CHAT_ID")
            elif service_name == "ambulance":
                chat_id = os.environ.get("TELEGRAM_AMBULANCE_CHAT_ID")
            else:
                chat_id = os.environ.get("TELEGRAM_POLICE_CHAT_ID")
        
        if not (bot_token and chat_id):
            sys.stderr.write(f"[integrated_client] DEBUG ({service_name}): Bot token present: {bool(bot_token)}, Chat ID present: {bool(chat_id)}\n")
            sys.stderr.flush()
            alert_text = (
                f"{alert_prefix} INCIDENT DETECTED\n"
                f"Type: {decision.get('incident_type', 'Unknown').upper()}\n"
                f"Priority: {decision.get('priority', 'Unknown').upper()}\n"
                f"Reasoning:\n{decision.get('reasoning', 'No details available')}\n\n"
                f"Recommended Actions:\n" + "\n".join(f"• {a}" for a in decision.get('actions', ['Review footage'])) + "\n\n"
                f"Frames Analyzed: {len(described_frames)}\n"
            )
            sys.stderr.write(f"[integrated_client][DRY-RUN] {service_name.upper()} alert:\n{alert_text}\n")
            sys.stderr.flush()
            return f"(DRY-RUN) {service_name} alert logged to stderr"

        wrapper_path = self.telegram_server_path.parent / "server_wrapper.py"
        if wrapper_path.exists():
            server_script = wrapper_path
        else:
            server_script = self.telegram_server_path
        
        # Create environment with service-specific token
        env = os.environ.copy()
        env["TELEGRAM_BOT_TOKEN"] = bot_token  # Set the token for the subprocess
        env["TELEGRAM_POLICE_CHAT_ID"] = chat_id if service_name == "police" else env.get("TELEGRAM_POLICE_CHAT_ID", "")
        env["TELEGRAM_AMBULANCE_CHAT_ID"] = chat_id if service_name == "ambulance" else env.get("TELEGRAM_AMBULANCE_CHAT_ID", "")
        
        telegram_server_params = StdioServerParameters(
            command="python",
            args=[str(server_script)],
            env=env
        )

        # Generate service-specific reasoning
        service_reasoning = await self._generate_service_reasoning(
            decision=decision,
            described_frames=described_frames,
            service_name=service_name
        )
        
        # Adjust priority for ambulance if it's a minor medical issue
        priority = decision.get('priority', 'Unknown')
        if service_name == "ambulance" and decision.get('incident_type', '').lower() in ['theft', 'robbery', 'vandalism']:
            # For non-medical incidents, ambulance priority is lower
            if priority == "High":
                priority = "Medium"
            elif priority == "Critical":
                priority = "High"
        
        alert_text = f"""{alert_prefix}

**Type:** {decision.get('incident_type', 'Unknown').upper()}
**Priority:** {priority.upper()}

**Reasoning:**
{service_reasoning}

**Recommended Actions:**
{chr(10).join(f"• {action}" for action in decision.get('actions', ['Review footage']))}

**Frames Analyzed:** {len(described_frames)}
**Detection Time:** 2025-12-10

---
Awaiting questions..."""

        sys.stderr.write(f"[integrated_client] Sending {service_name} Telegram alert...\n")
        sys.stderr.write(f"[integrated_client] Bot token: {bot_token[:20] if bot_token else 'None'}...\n")
        sys.stderr.write(f"[integrated_client] Chat ID: {chat_id}\n")
        sys.stderr.flush()

        try:
            async with stdio_client(telegram_server_params) as (read, write):
                async with ClientSession(read, write) as session:
                    await session.initialize()
                    sys.stderr.write(f"[integrated_client] Telegram server connected, sending {service_name} alert...\n")
                    sys.stderr.flush()

                    frames_to_send = []
                    if original_frames:
                        for i, orig_frame in enumerate(original_frames[:5]):  # Limit to 5 frames
                            frame_to_send = orig_frame.copy()
                            if i < len(described_frames):
                                desc_frame = described_frames[i]
                                if isinstance(desc_frame, dict):
                                    frame_to_send["description"] = desc_frame.get("description", "")
                                else:
                                    frame_to_send["description"] = str(desc_frame)
                            frames_to_send.append(frame_to_send)
                    
                    notify_args = {
                        "incident_report": alert_text,
                        "chat_id": chat_id,
                        "service": service_name
                    }
                    if frames_to_send:
                        notify_args["frames"] = frames_to_send
                        sys.stderr.write(f"[integrated_client] Including {len(frames_to_send)} frames with {service_name} alert\n")
                        sys.stderr.flush()
                    
                    result = await asyncio.wait_for(
                        session.call_tool(
                            "notify_police",
                            notify_args
                        ),
                        timeout=60.0
                    )
                    
                    result_text = result.content[0].text if result.content else "No response"
                    sys.stderr.write(f"[integrated_client] {service_name} Telegram server response: {result_text}\n")
                    sys.stderr.flush()
                    
                    if "Failed" in result_text or "Error" in result_text:
                        return f"❌ {result_text}"
                    return f"✅ Alert sent to {service_name.upper()} Telegram chat"
        except asyncio.TimeoutError:
            sys.stderr.write(f"[integrated_client] {service_name} Telegram send timed out after 60s\n")
            sys.stderr.flush()
            return f"❌ {service_name} send timed out"
        except Exception as e:
            sys.stderr.write(f"[integrated_client] Error sending {service_name} alert: {e}\n")
            sys.stderr.flush()
            return f"❌ {service_name} send failed: {e}"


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

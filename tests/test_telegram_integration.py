#!/usr/bin/env python3
"""Test script to verify Telegram integration works"""
import asyncio
import os
import sys
from pathlib import Path

# Ensure we're in the right directory
sys.path.insert(0, str(Path(__file__).parent))

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

async def test_telegram():
    print("=" * 60)
    print("Testing Telegram Integration")
    print("=" * 60)
    print()
    
    # Check environment variables
    bot_token = os.environ.get("TELEGRAM_BOT_TOKEN")
    chat_id = os.environ.get("TELEGRAM_POLICE_CHAT_ID")
    
    print("Environment Variables:")
    print(f"  TELEGRAM_BOT_TOKEN: {'SET' if bot_token else 'NOT SET'}")
    if bot_token:
        print(f"    Value: {bot_token[:20]}...")
    print(f"  TELEGRAM_POLICE_CHAT_ID: {'SET' if chat_id else 'NOT SET'}")
    if chat_id:
        print(f"    Value: {chat_id}")
    print()
    
    if not bot_token or not chat_id:
        print("❌ Environment variables not set!")
        print("   Please set them first:")
        print("   export TELEGRAM_BOT_TOKEN='your_token'")
        print("   export TELEGRAM_POLICE_CHAT_ID='your_chat_id'")
        return
    
    # Test Telegram server
    telegram_server_path = Path(__file__).parent / "telegram" / "server_mcp_stdio.py"
    
    if not telegram_server_path.exists():
        print(f"❌ Telegram server not found: {telegram_server_path}")
        return
    
    print("Connecting to Telegram server...")
    telegram_server_params = StdioServerParameters(
        command="python",
        args=[str(telegram_server_path)]
    )
    
    try:
        async with stdio_client(telegram_server_params) as (read, write):
            async with ClientSession(read, write) as session:
                await session.initialize()
                print("✅ Connected to Telegram server")
                print()
                
                # Test sending a message
                print("Sending test message...")
                test_message = "🧪 Test alert from integration test\n\nThis is a test to verify the Telegram bot is working correctly!"
                
                result = await session.call_tool(
                    "notify_police",
                    {"incident_report": test_message}
                )
                
                result_text = result.content[0].text if result.content else "No response"
                print(f"Result: {result_text}")
                print()
                
                if "sent" in result_text.lower() or "success" in result_text.lower():
                    print("✅ SUCCESS! Message should be in your Telegram!")
                elif "dry-run" in result_text.lower():
                    print("⚠️  Running in DRY-RUN mode - check if env vars are passed to subprocess")
                else:
                    print(f"❌ Failed: {result_text}")
                    
    except Exception as e:
        print(f"❌ Error: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    asyncio.run(test_telegram())



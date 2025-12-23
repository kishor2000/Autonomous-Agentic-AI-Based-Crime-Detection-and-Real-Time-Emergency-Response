#!/usr/bin/env python3
"""
Test script to send a message and verify chat ID
"""
import requests
import sys

BOT_TOKEN = "8249036230:AAFcXzJklTu6-5noE6TC7mwCvRZVeuo7x74"

# Try the current chat ID
CHAT_ID = "995869518"

print("=" * 60)
print("Testing Telegram Message Send")
print("=" * 60)
print(f"Bot Token: {BOT_TOKEN[:15]}...")
print(f"Chat ID: {CHAT_ID}")
print()

# Test 1: Try sending to the current chat ID
print("Test 1: Sending message to current Chat ID...")
url = f"https://api.telegram.org/bot{BOT_TOKEN}/sendMessage"
payload = {
    "chat_id": CHAT_ID,
    "text": "🧪 Test message - If you see this, your Chat ID is correct!"
}

try:
    resp = requests.post(url, json=payload, timeout=10)
    print(f"Status Code: {resp.status_code}")
    
    if resp.status_code == 200:
        data = resp.json()
        if data.get("ok"):
            print("✅ SUCCESS! Message sent!")
            print(f"   Message ID: {data['result']['message_id']}")
            print()
            print("Your Chat ID is CORRECT: 995869518")
            print("Check your Telegram - you should see the test message!")
            sys.exit(0)
        else:
            print(f"❌ API Error: {data}")
    else:
        data = resp.json() if resp.content else {}
        error_code = data.get("error_code", "Unknown")
        description = data.get("description", resp.text)
        
        print(f"❌ Failed to send (Status {resp.status_code})")
        print(f"   Error Code: {error_code}")
        print(f"   Description: {description}")
        print()
        
        if "chat not found" in description.lower():
            print("=" * 60)
            print("CHAT ID IS WRONG OR BOT NOT STARTED")
            print("=" * 60)
            print()
            print("Please do the following:")
            print("1. Open Telegram")
            print("2. Search for: @Melco_bot")
            print("3. Click 'Start' or send any message")
            print("4. Then run: python3 get_chat_id.py")
            print()
            print("Or send a NEW message to the bot RIGHT NOW, and I'll capture it.")
            
except Exception as e:
    print(f"❌ Error: {e}")

print()
print("=" * 60)
print("Trying to get your Chat ID from recent messages...")
print("=" * 60)

# Try to get updates
url = f"https://api.telegram.org/bot{BOT_TOKEN}/getUpdates"
try:
    resp = requests.get(url, timeout=10)
    if resp.status_code == 200:
        data = resp.json()
        if data.get("ok"):
            updates = data.get("result", [])
            if updates:
                print(f"Found {len(updates)} recent message(s):")
                for update in updates:
                    if "message" in update:
                        msg = update["message"]
                        chat = msg.get("chat", {})
                        chat_id = chat.get("id")
                        print(f"   Chat ID: {chat_id}")
                        print(f"   Message: {msg.get('text', '')[:50]}")
            else:
                print("No recent messages found.")
                print("Send a NEW message to @Melco_bot now, then run:")
                print("   python3 get_chat_id.py")
except Exception as e:
    print(f"Error getting updates: {e}")



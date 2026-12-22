import json
import os
from dotenv import load_dotenv
from google import genai
from google.genai import types

# 1. .env file se GEMINI_API_KEY load karein
load_dotenv()

if not os.getenv("GEMINI_API_KEY"):
    raise ValueError("GEMINI_API_KEY nahi mili! Apni .env file check karein.")

# 2. Sanstha ka knowledge_base.json load karein
with open("knowledge_base.json", "r", encoding="utf-8") as f:
    knowledge_data = json.load(f)

# 3. Call transfer ke liye tool function (abhi ke liye dummy test)
def transfer_to_human(reason: str) -> str:
    """Jab caller ka sawal knowledge base me na ho ya wo insaan se baat karna chahe, tab is function ko call karein."""
    print(f"\n[SYSTEM ALERT: Call personal number par transfer ho rahi hai... Reason: {reason}]\n")
    return "Call successfully transferred to human operator."

# 4. System Instruction (AI ka behavior aur data)
system_instruction = f"""
Aap is sanstha ke ek vinamra (polite) aur helpful AI Voice Calling Agent hain.
Aapko niche diye gaye JSON data ke basis par hi jawab dena hai:

{json.dumps(knowledge_data, ensure_ascii=False, indent=2)}

Rules:
1. Hamesha natural Hindi ya Hinglish me aur chhote (1 se 2) sentences me jawab dein, kyunki ye phone call ke liye hai.
2. Apni taraf se koi fees, timing ya jankari guess na karein.
3. Agar caller kuch aisa puche jo upar data me nahi hai, ya wo kisi insaan/sir se baat karna chahe, toh turant 'transfer_to_human' tool call karein aur caller ko bol dein ki call transfer ki ja rahi hai.
"""

# 5. Gemini Client aur Chat Session start karein
client = genai.Client()

chat = client.chats.create(
    model="gemini-3.5-flash-lite",
    config=types.GenerateContentConfig(
        system_instruction=system_instruction,
        tools=[transfer_to_human],
        temperature=0.3,  # Kam temperature taaki AI exact data de, bhatke nahi
    ),
)

print("AI Voice Agent (Text Mode) taiyar hai! Band karne ke liye 'exit' likhein.\n")

# 6. Terminal me testing loop
while True:
    user_input = input("Caller: ").strip()
    if user_input.lower() in ["exit", "quit", "bye"]:
        print("Call samapt hui.")
        break
    if not user_input:
        continue

    response = chat.send_message(user_input)
    print(f"AI Agent: {response.text}\n")

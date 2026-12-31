"""Call the local server with the OpenAI Python SDK (pip install openai).

    export OPENAI_BASE_URL=http://127.0.0.1:8080/v1
    export OPENAI_API_KEY=<your LLAMA_API_KEY>
    python examples/client.py
"""
from openai import OpenAI

client = OpenAI()  # reads OPENAI_BASE_URL and OPENAI_API_KEY

response = client.chat.completions.create(
    model="qwen4",
    messages=[{"role": "user", "content": "Give me three tips for writing clear commit messages."}],
    reasoning_effort="low",  # "off" answers at once; "high" / "xhigh" think longer (capped by --reasoning-budget)
)

message = response.choices[0].message
thinking = getattr(message, "reasoning_content", None)  # llama.cpp returns thinking separately
if thinking:
    print(f"[thought for {len(thinking)} characters]\n")
print(message.content)

# Streaming:
stream = client.chat.completions.create(
    model="qwen4",
    messages=[{"role": "user", "content": "Count from 1 to 5."}],
    reasoning_effort="off",
    stream=True,
)
for chunk in stream:
    if chunk.choices and chunk.choices[0].delta.content:
        print(chunk.choices[0].delta.content, end="", flush=True)
print()

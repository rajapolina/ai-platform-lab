from openai import OpenAI
client = OpenAI(base_url="http://localhost:11434/v1", api_key="unused")
r = client.chat.completions.create(
    model="qwen2.5:0.5b",
    messages=[{"role": "user", "content": "What is a Kubernetes Service? 2 lines."}],
)
print(r.choices[0].message.content)
print(r.usage)

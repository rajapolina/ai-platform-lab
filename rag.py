from openai import OpenAI
c = OpenAI(base_url="http://localhost:11434/v1", api_key="ollama")
docs = ["A Service gives pods a stable IP and DNS name.",
        "A PVC asks for disk storage that outlives a pod, so files such as downloaded models survive a restart.",
        "A Deployment keeps the set number of replicas running."]
emb = lambda t: c.embeddings.create(model="nomic-embed-text", input=t).data[0].embedding
cos = lambda a, b: sum(x*y for x, y in zip(a, b)) / (sum(x*x for x in a)**.5 * sum(y*y for y in b)**.5)
q = "How do I keep model files after a restart?"
qe = emb("search_query: " + q)
scores = {d: cos(qe, emb("search_document: " + d)) for d in docs}
for d, s in scores.items():
    print(round(s, 3), d)
best = max(scores, key=scores.get)
r = c.chat.completions.create(model="qwen2.5:1.5b",
    messages=[{"role": "system", "content": "Answer in one short sentence using only the context. If the context doesn't answer it, say you don't know."},
              {"role": "user", "content": f"Context: {best}\nQuestion: {q}"}])
print("Found:", best)
print(r.choices[0].message.content)

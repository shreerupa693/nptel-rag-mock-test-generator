import json
import os
import pandas as pd
from google import genai
import time
from google.genai.errors import ServerError

from step2_database import NPTELVectorDB
from step3_cloud_api import ask_cloud_llm
from dotenv import load_dotenv

load_dotenv()

TEST_SET = [
    {
        "question": "What is MQTT and why is it used in IIoT?",
        "ground_truth": "MQTT is a lightweight publish-subscribe messaging protocol designed for constrained devices and low-bandwidth, unreliable networks in IoT/IIoT.",
    },
    {
        "question": "What is the difference between a sensor and an actuator?",
        "ground_truth": "A sensor measures physical phenomena and converts them into electrical signals, while an actuator converts electrical signals into physical action.",
    },
]

db = NPTELVectorDB()
api_key = os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")
if not api_key:
    raise RuntimeError("Set GOOGLE_API_KEY or GEMINI_API_KEY in .env or environment.")
client = genai.Client(api_key=api_key)
rows = []

for item in TEST_SET:
    q = item["question"]
    results = db.query_similarity(q, top_k=4)
    ctx_list = [r["text"] for r in results]
    context_str = "\n\n".join(ctx_list)

    prompt = f"Answer using ONLY the context below.\n\nContext:\n{context_str}\n\nQuestion: {q}"
    ans = ask_cloud_llm(q, results)

    judge_prompt = f"""Score this RAG response from 0.0 to 1.0 on three metrics. Return ONLY valid JSON with keys faithfulness, context_relevance, answer_correctness.

Question: {q}
Ground Truth: {item["ground_truth"]}
Retrieved Context: {context_str[:4000]}
Answer: {ans}
"""
  

judge_resp = None
for attempt in range(4):
    try:
        judge_resp = client.models.generate_content(
            model="gemini-3.5-flash-lite",
            contents=judge_prompt,
        )
        break
    except ServerError:
        if attempt == 3:
            raise
        time.sleep(2 * (attempt + 1))
    
raw = (judge_resp.text or "").strip().removeprefix("```json").removeprefix("```").removesuffix("```").strip()
try:
        scores = json.loads(raw)
except Exception as e:
        print(f"Judge JSON parse failed for '{q}': {e}\nRAW: {raw[:300]}")
        scores = {}
rows.append({
        "question": q,
        "answer": ans,
        "faithfulness": scores.get("faithfulness", 0.0),
        "context_relevance": scores.get("context_relevance", 0.0),
        "answer_correctness": scores.get("answer_correctness", 0.0),
})
time.sleep(1.5)
df = pd.DataFrame(rows)
if df.empty:
    print("No evaluation rows were recorded.")
else:
    cols = ["question", "faithfulness", "context_relevance", "answer_correctness"]
    print(df[cols])
    print("\nMeans:\n", df[cols[1:]].mean())
    df.to_csv("ragas_results.csv", index=False)
import json
import sys
sys.path.insert(0, "backend")
from app.services.vector_store import vector_store

with open("data/sample_legal_data.json", "r", encoding="utf-8") as f:
    docs = json.load(f)

print("Adding", len(docs), "documents...")
count = vector_store.add_documents(docs)
print("Added:", count)
print("Total:", vector_store.count())

print()
print("=== Test: 劳动合同到期不续签 ===")
results = vector_store.search("劳动合同到期不续签有赔偿吗")
for r in results:
    src = r["metadata"]["source"]
    title = r["metadata"]["title"]
    dist = r["distance"]
    content = r["content"][:80]
    print(f"  [{src}] {title} (dist: {dist:.4f})")
    print(f"  {content}...")
    print()

print("=== Test: 离婚财产分割 ===")
results = vector_store.search("离婚财产怎么分割")
for r in results:
    src = r["metadata"]["source"]
    title = r["metadata"]["title"]
    dist = r["distance"]
    print(f"  [{src}] {title} (dist: {dist:.4f})")

import json, sys
sys.path.insert(0, "backend")
from app.services.vector_store import vector_store

print("Total docs:", vector_store.count())

results = vector_store.search("被公司无故开除怎么办")
print("\nQuery: 被公司无故开除怎么办")
for r in results[:3]:
    src = r["metadata"]["source"]
    title = r["metadata"]["title"]
    dist = r["distance"]
    content = r["content"][:60]
    print(f"  [{src}] {title} (dist: {dist:.4f})")
    print(f"  {content}...")

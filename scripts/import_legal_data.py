"""
法律数据导入脚本

用法：
    python scripts/import_legal_data.py <data_file>

支持格式：
    - JSON: [{"title": "...", "content": "...", "source": "...", "category": "..."}]
    - CSV:  title,content,source,category
    - TXT:  纯文本（整个文件作为一篇文档导入）

示例：
    python scripts/import_legal_data.py data/民法典.json
    python scripts/import_legal_data.py data/劳动合同法.csv
"""

import json
import csv
import sys
import os
from pathlib import Path

# 将 backend 目录加入 sys.path，使 from app.xxx 能正常工作
project_root = Path(__file__).resolve().parent.parent
backend_dir = project_root / "backend"
sys.path.insert(0, str(backend_dir))

from app.services.vector_store import vector_store


def load_json(filepath: str) -> list:
    with open(filepath, "r", encoding="utf-8") as f:
        data = json.load(f)
    if isinstance(data, dict):
        return [data]
    return data


def load_csv(filepath: str) -> list:
    documents = []
    with open(filepath, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            documents.append({
                "title": row.get("title", ""),
                "content": row.get("content", ""),
                "source": row.get("source", ""),
                "category": row.get("category", ""),
            })
    return documents


def load_txt(filepath: str) -> list:
    with open(filepath, "r", encoding="utf-8") as f:
        content = f.read()
    filename = Path(filepath).stem
    return [{
        "title": filename,
        "content": content,
        "source": "upload",
        "category": "text",
    }]


def main():
    if len(sys.argv) < 2:
        print("用法: python scripts/import_legal_data.py <data_file>")
        sys.exit(1)

    filepath = sys.argv[1]
    if not os.path.exists(filepath):
        print(f"错误: 文件不存在 - {filepath}")
        sys.exit(1)

    ext = Path(filepath).suffix.lower()
    loaders = {
        ".json": load_json,
        ".csv": load_csv,
        ".txt": load_txt,
    }

    loader = loaders.get(ext)
    if not loader:
        print(f"错误: 不支持的文件格式 '{ext}'，请使用 .json, .csv 或 .txt")
        sys.exit(1)

    print(f"正在加载文件: {filepath}")
    documents = loader(filepath)

    valid_docs = [d for d in documents if d.get("content", "").strip()]
    if not valid_docs:
        print("错误: 文件中没有有效的文档内容")
        sys.exit(1)

    print(f"共加载 {len(valid_docs)} 篇有效文档，正在导入向量知识库...")
    count = vector_store.add_documents(valid_docs)
    print(f"成功导入 {count} 篇文档到法律知识库")
    print(f"知识库当前总量: {vector_store.count()} 篇")


if __name__ == "__main__":
    main()

"""
法律智能模型训练脚本
基于 CAIL2018 数据集训练：
1. 罪名预测（多标签分类）
2. 法条推荐（多标签分类）
3. 刑期预测（回归）
支持断点续训机制
"""

import json
import os
import sys
import logging
import pickle
from pathlib import Path
from collections import Counter

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import numpy as np
from sklearn.preprocessing import MultiLabelBinarizer, LabelEncoder
from sklearn.model_selection import train_test_split
from tqdm import tqdm

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root / "backend"))

from app.core.config import settings
from app.services.legal_analysis import LegalTextCNN, SimpleVocab

MODELS_DIR = Path(__file__).resolve().parent.parent / "backend" / "app" / "models_trained"
MODELS_DIR.mkdir(parents=True, exist_ok=True)

# ========== GPU 配置 ==========
if torch.cuda.is_available():
    DEVICE = torch.device("cuda")
    gpu_name = torch.cuda.get_device_name(0)
    gpu_mem = torch.cuda.get_device_properties(0).total_memory / 1024**3
    logger.info(f"Using GPU: {gpu_name} ({gpu_mem:.1f} GB)")
    torch.backends.cudnn.benchmark = True
    torch.backends.cudnn.enabled = True
else:
    DEVICE = torch.device("cpu")
    logger.info("CUDA not available, using CPU")
logger.info(f"Using device: {DEVICE}")


# ========== 数据加载 ==========

def load_cail_data(file_paths, max_samples=None):
    """加载 CAIL2018 数据"""
    data = []
    for fp in file_paths:
        path = Path(fp)
        if not path.exists():
            logger.warning(f"File not found: {path}")
            continue
        logger.info(f"Loading {path}...")
        with open(path, "r", encoding="utf-8") as f:
            for i, line in enumerate(f):
                if max_samples and i >= max_samples:
                    break
                try:
                    item = json.loads(line.strip())
                    fact = item.get("fact", "")
                    meta = item.get("meta", {})
                    accusations = meta.get("accusation", [])
                    articles = meta.get("relevant_articles", [])
                    term = meta.get("term_of_imprisonment", {})
                    imprisonment = term.get("imprisonment", 0)
                    death = term.get("death_penalty", False)
                    life = term.get("life_imprisonment", False)

                    if not fact or not accusations:
                        continue

                    # 归一化法条编号
                    articles = [str(a) for a in articles]

                    data.append({
                        "fact": fact,
                        "accusation": accusations,
                        "articles": articles,
                        "imprisonment": imprisonment,
                        "death_penalty": death,
                        "life_imprisonment": life,
                    })
                except json.JSONDecodeError:
                    continue
    logger.info(f"Loaded {len(data)} samples")
    return data


class LegalDataset(Dataset):
    def __init__(self, data, vocab, acc_binarizer, art_binarizer, max_len=512):
        self.data = data
        self.vocab = vocab
        self.acc_binarizer = acc_binarizer
        self.art_binarizer = art_binarizer
        self.max_len = max_len

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        item = self.data[idx]
        input_ids = torch.tensor(self.vocab.encode(item["fact"], self.max_len), dtype=torch.long)
        acc_labels = torch.tensor(self.acc_binarizer.transform([item["accusation"]])[0], dtype=torch.float32)
        art_labels = torch.tensor(self.art_binarizer.transform([item["articles"]])[0], dtype=torch.float32)
        term = torch.tensor(item["imprisonment"] / 300.0, dtype=torch.float32)  # 归一化到0-1
        if item["death_penalty"]:
            death_label = 2
        elif item["life_imprisonment"]:
            death_label = 1
        else:
            death_label = 0
        death_label = torch.tensor(death_label, dtype=torch.long)
        return input_ids, acc_labels, art_labels, term, death_label

# 👇 修改点 1：增加 resume 参数
def train_model(max_samples=20000, num_epochs=3, resume=False):
    """主训练流程"""
    data_dir = project_root / "final_all_data"
    train_files = [
        str(data_dir / "exercise_contest" / "data_train.json"),
        str(data_dir / "first_stage" / "train.json"),
    ]

    data = load_cail_data(train_files, max_samples=max_samples)

    if len(data) == 0:
        logger.error("No training data loaded!")
        return

    # 准备标签
    all_accusations = list(set(a for d in data for a in d["accusation"]))
    all_articles = list(set(a for d in data for a in d["articles"]))

    logger.info(f"Unique accusations: {len(all_accusations)}")
    logger.info(f"Unique articles: {len(all_articles)}")

    acc_binarizer = MultiLabelBinarizer(classes=sorted(all_accusations))
    acc_binarizer.fit([d["accusation"] for d in data])

    art_binarizer = MultiLabelBinarizer(classes=sorted(all_articles))
    art_binarizer.fit([d["articles"] for d in data])

    # 构建词表
    vocab = SimpleVocab()
    vocab.build([d["fact"] for d in data])

    # 划分数据集
    train_data, val_data = train_test_split(data, test_size=0.1, random_state=42)
    logger.info(f"Train: {len(train_data)}, Val: {len(val_data)}")

    train_dataset = LegalDataset(train_data, vocab, acc_binarizer, art_binarizer)
    val_dataset = LegalDataset(val_data, vocab, acc_binarizer, art_binarizer)

    is_gpu = DEVICE.type == "cuda"
    batch_size = 256 if is_gpu else 128
    num_workers = 4 if is_gpu else 0
    pin_memory = is_gpu

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True,
                              num_workers=num_workers, pin_memory=pin_memory)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False,
                            num_workers=num_workers, pin_memory=pin_memory)

    model = LegalTextCNN(
        vocab_size=len(vocab.word2idx),
        num_accusations=len(all_accusations),
        num_articles=len(all_articles),
    ).to(DEVICE)

    acc_criterion = nn.BCEWithLogitsLoss()
    art_criterion = nn.BCEWithLogitsLoss()
    term_criterion = nn.MSELoss()
    death_criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=10)

    # ========================================== #
    # 👇 修改点 2：读取断点进度（读档）
    # ========================================== #
    start_epoch = 0
    checkpoint_path = MODELS_DIR / "checkpoint_latest.pt"
    
    if resume and checkpoint_path.exists():
        logger.info("🔍 发现断点存档！正在恢复训练进度...")
        checkpoint = torch.load(str(checkpoint_path), map_location=DEVICE)
        
        model.load_state_dict(checkpoint['model_state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        start_epoch = checkpoint['epoch'] + 1
        
        logger.info(f"✅ 成功读取进度，将从第 {start_epoch + 1} 轮继续训练！")

    # ========== 训练循环 ==========
    # 👇 修改点 3：循环起点改为 start_epoch
    for epoch in range(start_epoch, num_epochs):
        model.train()
        total_loss = 0
        
        train_pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{num_epochs} [Train]", leave=False)
        for batch in train_pbar:
            input_ids, acc_labels, art_labels, term_labels, death_labels = [x.to(DEVICE) for x in batch]

            optimizer.zero_grad()
            acc_out, art_out, term_out, death_out = model(input_ids)

            loss = (acc_criterion(acc_out, acc_labels) +
                    art_criterion(art_out, art_labels) +
                    term_criterion(term_out, term_labels) * 0.5 +
                    death_criterion(death_out, death_labels) * 0.3)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            total_loss += loss.item()
            
            train_pbar.set_postfix({'loss': f"{loss.item():.4f}"})

        scheduler.step()
        current_lr = scheduler.get_last_lr()[0]

        # ========== 验证循环 ==========
        model.eval()
        val_loss = 0
        val_pbar = tqdm(val_loader, desc=f"Epoch {epoch+1}/{num_epochs} [Val]", leave=False)
        with torch.no_grad():
            for batch in val_pbar:
                input_ids, acc_labels, art_labels, term_labels, death_labels = [x.to(DEVICE) for x in batch]
                acc_out, art_out, term_out, death_out = model(input_ids)
                loss = (acc_criterion(acc_out, acc_labels) +
                        art_criterion(art_out, art_labels) +
                        term_criterion(term_out, term_labels) * 0.5 +
                        death_criterion(death_out, death_labels) * 0.3)
                val_loss += loss.item()

        logger.info(f"Epoch {epoch+1}/{num_epochs} - Train Loss: {total_loss/len(train_loader):.4f} - Val Loss: {val_loss/len(val_loader):.4f} - LR: {current_lr:.2e}")

        # ========================================== #
        # 👇 修改点 4：每个 Epoch 结束后保存断点（存档）
        # ========================================== #
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'scheduler_state_dict': scheduler.state_dict()
        }
        torch.save(checkpoint, str(checkpoint_path))
        logger.info(f"💾 自动存档完成 (Epoch {epoch+1})")

    # 保存最终模型和标签编码器
    torch.save(model.state_dict(), str(MODELS_DIR / "legal_textcnn.pt"))
    with open(MODELS_DIR / "vocab.pkl", "wb") as f:
        pickle.dump(vocab, f)
    with open(MODELS_DIR / "acc_binarizer.pkl", "wb") as f:
        pickle.dump(acc_binarizer, f)
    with open(MODELS_DIR / "art_binarizer.pkl", "wb") as f:
        pickle.dump(art_binarizer, f)

    logger.info(f"Model saved to {MODELS_DIR}")
    logger.info("Training complete!")

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Train legal TextCNN model")
    parser.add_argument("--samples", type=int, default=20000,
                        help="Number of training samples to use (default: 20000, use -1 for all)")
    parser.add_argument("--epochs", type=int, default=3,
                        help="Number of training epochs (default: 3)")
    # 👇 修改点 5：添加命令行参数解析支持
    parser.add_argument("--resume", action="store_true",
                        help="如果设置，将尝试从上一次的断点继续训练")
    args = parser.parse_args()

    max_samples = None if args.samples < 0 else args.samples
    # 传入 resume 标志位
    train_model(max_samples=max_samples, num_epochs=args.epochs, resume=args.resume)
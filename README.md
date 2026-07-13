# 智能法律咨询系统

基于 **FastAPI + 阿里云通义千问 API + 深度学习** 的智能法律咨询系统，面向公众提供低成本、高效率的普惠法律 AI 服务。

---

## 项目介绍

### 解决什么问题

传统法律咨询服务存在以下痛点：

- **费用高昂**：律师咨询费动辄数百至数千元/小时，普通群众难以负担
- **门槛高**：法律法规体系庞杂，非专业人士难以精准查找和理解适用法条
- **效率低**：合同审查、案情分析等重复性工作耗费大量人工时间
- **覆盖不均**：优质法律服务资源集中在经济发达地区，偏远地区获取困难

本项目旨在通过 AI 技术降低法律服务的获取门槛，提供**精准、高效、免费**的法律智能辅助工具，让每个人都有能力获得基本的法律帮助。

---

## 技术栈

| 类别 | 技术 |
|------|------|
| 后端框架 | FastAPI |
| 前端 | HTML + Tailwind CSS（Gemini 风格） |
| 数据库 | SQLite + SQLAlchemy |
| 认证 | JWT (python-jose) + Bcrypt (passlib) |
| AI 服务 | 阿里云通义千问 API（对话 + Embedding） |
| 深度学习 | PyTorch + TextCNN |
| 向量检索 | 通义千问 Embedding API + numpy 余弦相似度 |
| 文件解析 | pdfplumber + python-docx |
| 测试 | pytest + httpx |

---

## 核心功能

### 1. RAG 精准法律问答（带引用来源）

用户提问 → 向量知识库检索相关法条 → 注入 LLM 上下文 → 开卷回答 + 引用来源展示

- 后端自动检索最匹配的 5 条法律条文
- AI 回答末尾标注【引用来源】，前端以折叠面板展示
- 数据导入后即可生效，无需训练

### 2. 案情要素提取与判决预测

输入案情描述，自动提取作案手段、涉案金额等要素，预测罪名和刑期区间。

- **规则模式**（默认）：关键词匹配 + 正则提取，无需模型
- **深度学习模式**（推荐）：基于 TextCNN 的多任务模型，同时预测罪名/法条/刑期
- 前端以置信度进度条、法条折叠面板等方式展示结果

### 3. 智能合同风险审查

上传 PDF/DOCX/TXT 合同文件，自动扫描 20 种常见风险点：

| 风险等级 | 示例 |
|---------|------|
| 🔴 高风险 | 违约金比例过高、管辖法院约定不明、免责条款无效 |
| 🟡 中风险 | 自动续期、保密期限不明、押金退还条件模糊 |
| 🟢 低风险 | 通知送达条款缺失、最终解释权条款无效 |

### 4. 法言法语与大白话互译

将日常口语转化为规范法律诉求，覆盖 50+ 常见场景：

| 大白话 | 法言法语 |
|--------|---------|
| 老板跑路了不发工资 | 用人单位拖欠劳动报酬，建议申请劳动仲裁 |
| 被打了 | 人身损害赔偿纠纷，建议报警处理 |
| 买到假货了 | 消费者权益纠纷，可要求退一赔三 |

---

## 项目成果

- **大规模法律知识库**：基于 CAIL2018 数据集构建，涵盖约 **290 万条**刑事案情数据，支持百万级数据的向量检索
- **深度学习判决预测模型**：基于 TextCNN 的多任务学习模型，同时预测罪名、法条、刑期三个维度，支持 GPU 加速训练与 CPU 推理
- **RAG 法律问答系统**：通义千问 LLM + 向量知识库检索增强，回答可追溯至具体法条来源
- **20 种合同风险点自动识别**：覆盖违约金、管辖法院、免责条款等常见法律风险
- **50+ 生活场景法律翻译**：覆盖劳动纠纷、人身损害、消费维权等常见场景
- **Web 端一体化交互**：FastAPI 直接托管前端页面，无需额外部署，开箱即用

---

## 快速启动

### 1. 安装依赖

```bash
cd ~/projects/0410
pip install -r requirements.txt
```

### 2. 配置环境变量

编辑 .env 文件：

```
TONGYI_QIANWEN_API_KEY=你的通义千问API密钥
LLM_MODEL=qwen-max

# RAG 向量知识库配置
VECTOR_STORE_PATH=./legal_vector_db
RAG_TOP_K=5
RAG_ENABLED=true
```

### 3. 导入法律知识库（可选，增强 RAG 回答准确性）

```bash
# 导入示例数据
python scripts/import_legal_data.py data/sample_legal_data.json

# 导入自定义数据（JSON/CSV/TXT 格式）
python scripts/import_legal_data.py your_legal_data.json
```

### 4. 启动服务

```bash
# 终端 1：启动后端
cd ~/projects/0410/backend
python -m uvicorn app.main:app --reload --host 0.0.0.0 --port 8080

# 终端 2：启动前端（可选，直接访问 http://localhost:8080 即可）
cd ~/projects/0410/web_frontend
python -m http.server 3000
```

### 5. 验证服务

- 后端 API 文档：http://localhost:8080/docs
- 前端界面：**http://localhost:8080**（FastAPI 自动托管静态页面）

---

## 项目结构

```
0410/
├── backend/                          # FastAPI 后端
│   ├── app/
│   │   ├── api/v1/                   # API 路由层
│   │   │   ├── auth.py               # 用户注册/登录
│   │   │   ├── chat.py               # 流式聊天（含 RAG 检索）
│   │   │   ├── history.py            # 会话历史 CRUD
│   │   │   ├── legal_knowledge.py    # 法律知识库管理
│   │   │   └── legal_analysis.py     # 判决预测/合同审查/翻译
│   │   ├── core/
│   │   │   ├── config.py             # 环境变量配置
│   │   │   └── database.py           # SQLAlchemy 数据库连接
│   │   ├── models/
│   │   │   ├── chat.py               # 聊天会话/消息模型
│   │   │   └── user.py               # 用户模型
│   │   ├── services/
│   │   │   ├── auth.py               # JWT + Bcrypt 认证
│   │   │   ├── chat_history.py       # 历史记录 CRUD
│   │   │   ├── tongyi_qianwen.py     # 通义千问 API 调用
│   │   │   ├── vector_store.py       # 向量知识库（Embedding API + numpy）
│   │   │   └── legal_analysis.py     # 法律智能分析引擎
│   │   ├── models_trained/           # 训练好的模型文件
│   │   ├── utils/
│   │   │   └── __init__.py
│   │   └── main.py                   # FastAPI 应用入口
│   ├── tests/                        # pytest 单元测试
│   ├── chat_history.db               # SQLite 数据库
│   └── test.db
├── web_frontend/
│   └── index.html                    # 前端页面
├── scripts/
│   ├── train_legal_models.py         # GPU 训练脚本
│   ├── import_legal_data.py          # 法律数据导入脚本
│   ├── test_vector_store.py          # 向量库测试
│   ├── test_search.py                # 检索测试
│   └── test_analysis.py              # 分析功能测试
├── data/
│   └── sample_legal_data.json        # 示例法律数据（12条）
├── final_all_data/                   # CAIL2018 数据集（约 290 万条）
│   ├── first_stage/                  # 第一阶段数据
│   │   ├── train.json
│   │   └── test.json
│   ├── exercise_contest/             # 练习赛数据
│   │   ├── data_train.json
│   │   ├── data_valid.json
│   │   └── data_test.json
│   ├── restData/
│   │   └── rest_data.json
│   └── final_test.json
├── legal_vector_db/                  # 向量知识库持久化目录
├── .env                              # 环境变量
├── requirements.txt                  # Python 依赖
└── README.md                         # 本文件
```

---

## GPU 训练脚本

### 前提条件

- 确保 PyTorch 已安装 CUDA 版本：



- 数据集位于 inal_all_data/ 目录（CAIL2018 格式，约 290 万条刑事案情数据）

### 训练命令



### GPU 加速说明

有 GPU 时脚本自动启用以下优化：

| 配置 | CPU | GPU |
|------|-----|-----|
| batch_size | 128 | 256 |
| num_workers | 0 | 4 |
| pin_memory | ❌ | ✅ |
| cuDNN benchmark | ❌ | ✅ |
| 优化器 | Adam | AdamW + CosineAnnealingLR |
| 梯度裁剪 | ❌ | ✅ |

训练完成后，模型文件保存在 ackend/app/models_trained/：
- legal_textcnn.pt — 模型权重
- ocab.pkl — 词表
- cc_binarizer.pkl — 罪名标签编码器
- rt_binarizer.pkl — 法条标签编码器

模型加载后，判决预测自动切换到深度学习模式；模型不存在时自动降级为规则模式。

---

## API 接口

### 认证接口（无需认证）

| 方法 | 路径 | 说明 |
|:----:|------|------|
| POST | /api/v1/auth/register | 用户注册 |
| POST | /api/v1/auth/login | 登录获取 Token |
| GET | /api/v1/auth/me | 获取当前用户信息 |

### 聊天接口（需要认证）

| 方法 | 路径 | 说明 |
|:----:|------|------|
| POST | /api/v1/chat/stream | 流式聊天（含 RAG 检索 + 引用来源） |

### 历史记录接口（需要认证）

| 方法 | 路径 | 说明 |
|:----:|------|------|
| GET | /api/v1/history/sessions | 获取所有会话 |
| GET | /api/v1/history/sessions/{id}/messages | 获取会话消息 |
| DELETE | /api/v1/history/sessions/{id} | 删除会话 |

### 法律知识库接口（需要认证）

| 方法 | 路径 | 说明 |
|:----:|------|------|
| POST | /api/v1/legal/upload | 上传文件导入法律文档 |
| POST | /api/v1/legal/documents | JSON 批量导入 |
| GET | /api/v1/legal/search?q=xxx | 语义检索知识库 |
| GET | /api/v1/legal/stats | 知识库统计 |
| DELETE | /api/v1/legal/clear | 清空知识库 |

### 法律分析接口（需要认证）

| 方法 | 路径 | 说明 |
|:----:|------|------|
| POST | /api/v1/analysis/predict | 案情判决预测 |
| POST | /api/v1/analysis/contract-review | 合同文本审查 |
| POST | /api/v1/analysis/contract-review/upload | 上传合同文件审查 |
| POST | /api/v1/analysis/translate | 法言法语互译 |
| GET | /api/v1/analysis/model-status | 模型加载状态 |

---

## 运行测试



---

## 环境要求

- Python 3.8+
- 阿里云通义千问 API Key
- （可选）NVIDIA GPU + CUDA 用于模型训练

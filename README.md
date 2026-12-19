# EnterpriseKnowledgeRAG

企业知识库检索增强问答系统。覆盖文档入库、混合检索、多通道路由问答、知识审核发布、权限控制、引用溯源与反馈治理的完整闭环。

## 功能概览

| 模块 | 能力 |
|---|---|
| 文档入库 | 支持 PDF / DOCX / Markdown / TXT / Excel / CSV / PPTX / HTML / EML，自动识别法规文档 |
| 文本切分 | 父子块切分、章节路径前置、中文标点感知断句、表格上下文增强 |
| 检索增强 | 正文向量 + 自动问题向量 + 稀疏向量三路召回，加权/RRF 融合，rerank 精排 |
| 智能问答 | LangGraph 四通道路由（直答 / 规则 / 混合 / 多跳），检索为空自动改写重试，低相关度拒答并建议转人工 |
| 知识治理 | 用户与角色、部门隔离、文档可见范围、审核发布、生效/失效时间、撤回与审计 |
| 版本管理 | 覆盖式与并存式两种策略，版本回滚，旧版本定时清理 |
| 权限控制 | 文档级 ACL，未发布/未授权内容不进入检索、上下文与引用 |
| 引用溯源 | 引用绑定文档/版本/切片/页码，历史回答可校验引用是否已过期 |
| 运营支撑 | 术语表、反馈工单、检索诊断、问答与治理统计、全链路健康检查 |
| 前端 | React + TypeScript + Vite + Tailwind，SSE 流式输出、引用卡片、知识库与文档管理 |

## 技术栈

- 后端：FastAPI、SQLAlchemy 2（async）、Alembic、Celery、LangGraph
- 存储：PostgreSQL、Milvus、Redis、MinIO
- 模型：BGE-M3（稠密 + 稀疏）、bge-reranker-base、Qwen3-30B-A3B-Instruct（vLLM，OpenAI 兼容）
- 前端：React 18、TypeScript、Vite、Tailwind CSS

模型服务独立部署在 AutoDL GPU 实例，本机通过 SSH 端口转发访问，`config.yaml` 中统一使用 `localhost` 地址。

## 目录结构

```
EnterpriseKnowledgeRAG/
├── app/
│   ├── api/              # HTTP 接口：认证、知识库、文档、问答、检索、工单、术语、管理
│   ├── clients/          # Milvus / MinIO / Redis / 模型服务客户端
│   ├── db/               # 异步与同步数据库会话
│   ├── governance/       # 审核、发布、失效、撤回、审计、引用版本校验
│   ├── ingest/           # 解析器、切分器、问题增强、版本管理、入库任务
│   ├── models/           # SQLAlchemy ORM 模型
│   ├── retrieval/        # 路由、检索、上下文组装、生成
│   ├── security/         # 密码哈希、签名 token、角色与文档 ACL
│   ├── config.py         # 配置加载
│   ├── main.py           # FastAPI 入口、中间件、SPA 托管
│   └── observability.py  # request_id 与日志
├── frontend/             # React 前端
├── migrations/           # Alembic 迁移
├── model_services/       # embedding / rerank 推理服务
├── scripts/              # 运维命令行、模型下载
├── tests/                # 后端测试
├── config.yaml           # 业务配置
├── docker-compose.storage.yml
├── requirements.txt
└── .env.example
```

## 快速开始

### 1. 前置条件

- Python 3.12，建议使用 conda 环境 `enterpriseknowledge`
- Node.js 18+
- Docker Desktop
- AutoDL 实例已部署 embedding / rerank / vLLM 三个模型服务（或使用本机 `model_services/` 回退）

### 2. 安装依赖

```powershell
conda create -n enterpriseknowledge python=3.12 -y
conda run -n enterpriseknowledge pip install -r requirements.txt

cd frontend
npm install
cd ..
```

### 3. 配置环境变量

```powershell
Copy-Item .env.example .env
```

按实际环境修改 `.env` 中的数据库、Redis、MinIO 密码，并设置 `RAG_AUTH__SECRET`（生产环境必填）。

### 4. 启动存储层

```powershell
docker compose -f docker-compose.storage.yml up -d
```

### 5. 初始化数据库与管理员

```powershell
conda run -n enterpriseknowledge python -m alembic upgrade head
conda run -n enterpriseknowledge python scripts/enterprise_admin.py init-admin
```

### 6. 启动应用

```powershell
# API
conda run -n enterpriseknowledge python -m uvicorn app.main:app --host 127.0.0.1 --port 8000

# Celery Worker
conda run -n enterpriseknowledge python -m celery -A app.ingest worker -Q high_priority -c 4 --pool=threads

# Celery Beat（定时发布/失效与旧版本清理）
conda run -n enterpriseknowledge python -m celery -A app.ingest beat --loglevel=INFO

# 前端开发服务器
cd frontend
npm run dev
```

Windows 下也可直接使用 `产物\启动脚本.ps1` 一键启动存储、隧道、Celery、API 与前端。

本机模型回退（无 AutoDL 时）：

```powershell
conda run -n enterpriseknowledge pip install modelscope FlagEmbedding
conda run -n enterpriseknowledge python scripts/download_models.py
conda run -n enterpriseknowledge python model_services/serve_embedding.py   # :8001
conda run -n enterpriseknowledge python model_services/serve_rerank.py      # :8002
```

LLM 需另行提供 OpenAI 兼容服务（本地 vLLM 等），并同步修改 `config.yaml` 中的 `models.llm.base_url` 与 `models.llm.model`。

### 7. 访问

- 前端：<http://localhost:5173>
- API 文档：<http://127.0.0.1:8000/docs>
- 健康检查：<http://127.0.0.1:8000/health>

前端生产构建：

```powershell
cd frontend
npm run build
```

构建产物 `frontend/dist` 会由 FastAPI 同源托管，无需额外 Web 服务器。

## 配置说明

主要配置在 `config.yaml`，支持环境变量 `RAG_` 前缀覆盖，嵌套层级使用双下划线：

```powershell
$env:RAG_RETRIEVE__RERANK__SCORE_THRESHOLD = "0.3"
```

| 配置段 | 说明 |
|---|---|
| `server` | API 监听地址、端口、CORS |
| `auth` | 登录鉴权、token 有效期、初始管理员 |
| `postgres` / `milvus` / `redis` / `minio` | 存储连接 |
| `models` | embedding / rerank / LLM 服务地址与参数 |
| `ingest` | 上传限制、幂等缓存、切分模板、问题增强、版本策略 |
| `retrieve` | 召回数量、融合方式、rerank、术语扩展、低相关度阈值 |
| `publish` / `feedback` | 审核发布策略、反馈建单 |
| `assemble` | 上下文窗口与 token 预算 |
| `router` | 路由模式、置信度阈值、反思重试、多跳步数 |
| `celery` / `logging` | 任务队列与日志 |

一致性要求：`models.llm.context_window`、`assemble.context_window` 与 vLLM 的 `--max-model-len` 需保持相同。

## 主要接口

| 方法 | 路径 | 说明 |
|---|---|---|
| POST | `/api/v1/auth/login` | 账号登录 |
| GET | `/api/v1/auth/me` | 当前用户 |
| POST/GET | `/api/v1/knowledge-bases` | 创建/列出知识库 |
| POST | `/api/v1/documents/upload` | 上传文档并提交入库任务 |
| GET | `/api/v1/documents?kb_id=` | 文档列表 |
| GET | `/api/v1/documents/{id}/status` | 入库/发布状态 |
| POST | `/api/v1/documents/{id}/review` | 审核通过或驳回 |
| POST | `/api/v1/documents/{id}/publish` | 发布 |
| POST | `/api/v1/documents/{id}/withdraw` | 撤回 |
| POST | `/api/v1/chat/completions` | 流式问答（SSE） |
| POST | `/api/v1/search` | 纯检索（调试/评估） |
| GET | `/api/v1/citations/{chunk_id}` | 引用原文 |
| POST | `/api/v1/feedback` | 点赞/点踩/转人工 |
| GET | `/api/v1/tickets` | 反馈工单 |
| GET/POST/PATCH/DELETE | `/api/v1/terms` | 术语表维护 |
| GET | `/api/v1/admin/query-logs` | 检索诊断 |
| GET | `/api/v1/admin/stats` | 治理统计 |

问答接口通过 SSE 依次返回：路由信息、增量文本、引用列表、结束标记；证据不足时返回拒答说明与转人工建议。

## 测试

```powershell
conda run -n enterpriseknowledge python -m pytest -q

cd frontend
npm test
npm run build
```

后端测试不依赖 PostgreSQL / Redis / Milvus / 模型服务，覆盖文件校验、切片、版本策略、ACL、token、术语扩展与鉴权中间件。

## 部署与文档

- 部署说明：`产物/部署说明.md`
- 架构与方案：`开发文档/RAG系统架构设计文档.md`、`开发文档/RAG系统方案设计文档.md`
- 配置基线：`开发文档/RAG系统基本配置文档.md`
- 模型层说明：`models/模型层说明.md`
- 全量部署：`开发文档/RAG系统部署文档.md`

## 注意事项

- `.env`、`产物/`、`logs/`、`开发文档/`、`frontend/dist/` 等目录已被 `.gitignore` 排除，不要提交密钥与运行时数据。
- 生产环境应清空静态 tokens，改用账号登录，并确保 `RAG_AUTH__SECRET` 为非默认随机值。
- 检索与问答强依赖模型服务；AutoDL 实例离线时该链路不可用。
- 文档发布后才可被员工检索；未发布、已撤回、已失效或超出权限范围的内容不会进入回答上下文。

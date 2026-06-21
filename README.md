# OpenCrux — LAN AI Hub Agent System

OpenCrux 是一个运行在局域网中枢机上的 AI 运维 Agent 分发平台系统。

通过 SSH 连接目标机器，由 LLM 自主推理并调用工具执行运维任务。多条终端共享一个中枢，每条终端终端附属的 Agent 由独立子进程管理，互不干扰。

![Dashboard 效果图](dashboard.png)

---

## 概述

### 它解决什么问题

当你管理着几十台 Linux 服务器、树莓派、开发板时，每台机器上的问题排查、日志分析、服务重启都要逐台 SSH 登录操作。个人 AI 编程助手（如 Claude Code、Cursor、GitHub Copilot）只能运行在安装了它们的本机上，无法跨机器工作，也不能自主执行运维任务。

OpenCrux 把 AI Agent 从"个人助理"升级为"局域网运维中枢"：

```
个人助理模式                          OpenCrux 中枢模式
┌─────────┐                          ┌─────────────────────────┐
│ 我的电脑 │ ← AI 只能操作这台机器        │ 中枢机 (OpenCrux)       │
└─────────┘                          │  ├─ Agent 推理引擎       │
                                     │  ├─ 任务队列            │
┌─────────┐                          │  └─ 终端注册表          │
│ 服务器 A │ ← 手动 SSH 过去操作         └──┬──┬──┬───────────────┘
└─────────┘                             │  │  │ SSH
                                        ▼  ▼  ▼
┌─────────┐                          ┌────┐┌────┐┌────┐
│ 服务器 B │ ← 又手动 SSH...            │  A ││  B ││  C │  ← 独立 Agent 操控对应终端机
└─────────┘                          └────┘└────┘└────┘
```

### 对比个人助理式 Agent 的核心优势

**部署一次，局域网全局通用。**

个人助理需要每台机器安装客户端、配置环境、维护版本。OpenCrux 只在中枢机部署一套，通过 SSH 覆盖局域网内所有目标机器——树莓派上跑着精简 Linux、甚至没有 Python 环境都没关系，只要 SSH 能通就能拥有一个独立的 agent 。

**Agent 不能动中枢机，只能动终端。**

个人助理运行在哪台机器上就对哪台机器拥有完整权限——它写的代码、执行的命令直接影响宿主机。OpenCrux 的 Agent 所在的中枢机对它自己是只读的：所有写入和命令执行必须通过 SSH 桥接到远程终端。中枢机不会因 Agent 的幻觉或恶意指令受损。

**一台 Dashboard 管理所有终端 agent 。**

所有终端的状态、任务队列、对话历史、Token 用量集中在一个 Web UI上。无需在多个 SSH 窗口间切换，不用记忆哪台机器的 IP 是多少、上次改了什么配置。

**程序化任务调度，行为可预测。**

个人助理的 Agent 收到一条指令就开始处理，多条指令之间没有调度逻辑。OpenCrux 的 Dispatch Loop 按优先级管理任务队列，代码决定何时执行哪个任务、何时加载历史上下文——LLM 只负责推理和工具调用，不参与调度决策。

**跨终端协同。**

Agent 在各终端间是独立的：比如"终端A附属的 Agent 在服务器A上检查 nginx 配置，如果发现问题，让终端B附属的 Agent 服务器B上做同样的检查"。个人助理不具备这种能力，因为它的视野局限在所在的那一台机器上。

**内网优先，轻量依赖。**

整套系统只需要 Python 3.11+ 和一个 Redis。不需要 Kubernetes、不需要消息队列中间件、不需要云端控制面。Agent 核心纯 Python 实现，零 LangChain/LangGraph 依赖，直接对接 OpenAI 兼容 API（DeepSeek、OpenAI、Claude、Ollama 均可）。

**进程级故障隔离。**

每条终端对应一个独立子进程。一台机器的 SSH 连接断了、Agent 推理异常、任务超时，只影响该终端自己，其他终端完全不受影响。个人助理的 Agent 进程崩溃，整个会话丢失。

### 典型使用场景

- **服务器集群运维**：统一管理 dev/staging/production 环境，Agent 在多台机器间对比配置、排查差异
- **边缘设备管理**：批量管理树莓派、NVIDIA Jetson 等设备，设备本身无需安装任何 Agent
- **开发板实验室**：插着十几块开发板的工控机，通过一个中枢统一调度烧录、测试、日志回收
- **家庭实验室**：管理 NAS、路由器、Home Assistant、Pi-hole 等自托管服务

---

## 安全性

OpenCrux 的安全模型建立在三个层面的隔离之上。

### SSH 密钥与密码对 Agent 完全不可见

终端注册时，SSH 密钥路径或密码由**主进程**持有并传递给 `SSHClient`。Agent 看到的只是一个抽象的 `ssh_execute` 工具——它只知道"可以在终端 X 上执行命令"，不知道认证凭据是什么。即使 LLM 被 prompt injection 诱导输出密钥，它也没有任何途径接触到这些信息。

```
注册时:   用户 ── 密钥/密码 ──▶ 主进程 ──▶ SSHClient (paramiko)

运行时:   Agent ── tool_call ──▶ ssh_execute("systemctl status nginx")
                                    ▲ 凭据从不出现在 LLM 上下文或工具参数中
```

### Agent 环境与中枢机隔离

中枢机自身的文件系统、进程列表、系统配置对 LLM **完全不可见且不可修改**。所有工具严格分为两类：

| 类别 | 运行位置 | 能力 |
|------|----------|------|
| Hub 工具 (`list_terminals`, `get_terminal_info`, `read_uploaded_files`, `web_search`) | 中枢机 | 只读查询 + 网页搜索 |
| Bridge 工具 (`ssh_execute`, `ssh_interactive`, `read_file`) | 目标机器（通过 SSH） | 可读可写 |

LLM 无法通过任何工具在中枢机上执行命令或修改文件。Agent 的任何操作都桥接到远程终端，中枢机始终是"只读的观察者"。

### SSH 连接由系统自动调度，非 Agent 自主管理

Agent 不能自行决定连接哪台机器、使用什么凭据。注册、连接、重连、注销全部由主进程的程序化逻辑控制：

- 终端注册 → 主进程 fork 子进程 → 子进程内部建立 SSH 连接
- 连接断开 → 巡检线程检测到离线 → 标记 error 状态 → 等待用户主动 `/reconnect`
- 终端注销 → 主进程发送哨兵 → 子进程清理资源并退出

Agent 只能在已经建立好的 SSH 会话上调用工具，无权控制连接生命周期。

---

## 设计理念

### 中枢不可变

中枢机是被管理的"大脑"，不是被操作的"手脚"。LLM 只能观察中枢状态、搜索网页、下发 SSH 指令——不能修改中枢自身。这条原则保证了即使 Agent 产生幻觉或遭遇恶意指令，中枢环境不受影响。

### 进程级隔离

每条终端对应一个独立子进程（`multiprocessing.Process`），通过 `multiprocessing.Queue` 接收指令。一个终端的崩溃、SSH 断连、LLM 异常不影响其他终端。子进程退出时自动清理对话文件、日志、上传文件和 Redis 记录。

### 程序化调度，非 LLM 自主调度

任务调度由 `Dispatch Loop`（主循环代码）按优先级执行，不是让 LLM 决定"下一个任务做什么"。调度器逐个取出任务、加载对应对话的历史上下文、调 ReAct Loop 执行——多任务之间互不抢占，行为由代码完全控制，可预测、可审计。

### 纯净的 ReAct 引擎

Agent 核心是纯 Python 实现的 ReAct 循环，零 LangChain / LangGraph 依赖，直接基于 OpenAI 兼容 API。依赖最小化带来的好处：出问题时没有黑盒框架需要排查，升级 LLM 只需换模型名和 API 地址。

### 旁路通信

子进程与前端不直接通信。Agent 产生的事件通过 Redis 中转（`RPUSH`），前端 SSE 端点轮询消费（`LRANGE`）。Redis 充当异步解耦的"黑板"：Agent 写完就走，前端按自己的节奏读取。断线重连时前端携带 cursor 跳过已消费事件，不丢消息不重复。

### 终端即公民

每台终端不是单纯的 SSH 连接，而是一个有身份的"公民"：拥有唯一 `terminal_id`、独立对话历史、独立任务队列、独立心跳上报。跨终端通信（`send_to_terminal`）支持 Agent 在多台机器间协同运维。

---

## 部署流程

### 前置条件

- Python 3.11+
- Redis（推荐 7.x）
- 中枢机能通过 SSH 访问目标机器（密码或密钥认证）

### 1. 安装依赖

```bash
pip install -r requirements.txt
```

### 2. 启动 Redis

```bash
redis-server
```

### 3. 配置 AI 服务商

```bash
python -m config.wizard
```

支持 OpenAI、Anthropic (Claude)、Ollama / vLLM 本地模型、以及任意兼容 OpenAI API 的服务商（DeepSeek、Groq 等）。

也可以直接编辑 `config/user_config.yaml`：

```yaml
user:
  ai:
    provider: custom
    api_key: sk-your-key
    model: deepseek-v4-pro
    base_url: https://api.deepseek.com
```

### 4. 启动中枢服务

```bash
python main.py
# 默认监听 http://0.0.0.0:8000
```

配置文件 `.env` 中可调整端口、Redis 连接、SSH 超时等参数。

### 5. 注册终端

通过 API 注册目标机器：

```bash
# 密码认证
curl -X POST http://localhost:8000/register \
  -H "Content-Type: application/json" \
  -d '{"terminal_id":"my-server","host":"192.168.1.100","port":22,"username":"root","password":"xxx"}'

# 密钥认证
curl -X POST http://localhost:8000/register \
  -H "Content-Type: application/json" \
  -d '{"terminal_id":"my-server","host":"192.168.1.100","port":22,"username":"root","private_key_path":"/home/user/.ssh/id_rsa"}'
```

注册后中枢自动 fork 子进程并建立 SSH 连接。可以在 Dashboard 或 `GET /status` 查看终端在线状态。

### 6. 打开 Dashboard

浏览器访问 `http://<中枢IP>:8000`，开始与 Agent 对话。

---

## 系统架构

```
┌──────────────────────────────────────────────────────────────────┐
│  浏览器 (Dashboard)                                               │
│  static/index.html — EventSource SSE 长连接                        │
└──────┬───────────────────────────────────────────────────────────┘
       │ POST /execute                    │ GET /stream/{tid} (SSE)
       ▼                                  ▼
┌──────────────────────────────────────────────────────────────────┐
│  FastAPI 主进程                                                    │
│                                                                   │
│  ┌──────────────┐  ┌─────────────────┐  ┌───────────────────────┐ │
│  │ API 路由      │  │ 进程注册表       │  │ 巡检线程              │ │
│  │ /register    │  │ {tid: Process}  │  │ 定期扫描 Redis 心跳   │ │
│  │ /execute     │  └─────────────────┘  │ 超时 → 标记离线+杀子进程│ │
│  │ /status      │                       └───────────────────────┘ │
│  │ /stream/{tid}│                                                 │
│  └──────────────┘                                                 │
└──────┬──────────────────────────┬────────────────────────────────┘
       │ multiprocessing.Queue    │ Redis (事件 + 状态)
       │ (每终端一条)              │
       ▼                          ▼
┌──────────────────────────────────────────────────────────────────┐
│  子进程 × N (每个受管终端一个)                                      │
│                                                                   │
│  ┌────────────┐  ┌───────────┐  ┌──────────────────────────────┐ │
│  │ TaskPool   │  │ Dispatch  │  │ ReAct Loop                   │ │
│  │ 优先级队列  │──▶  Loop     │──▶  while turns < 30:          │ │
│  │ 线程安全    │  │ 按优先级调度 │  │   LLM 推理 → 工具调用 → 观察  │ │
│  └────────────┘  └───────────┘  └───────────────┬──────────────┘ │
│                                                  │                │
│  ┌────────────┐  ┌───────────┐                   │                │
│  │ AgentLogger│  │ JSONL     │  ┌────────────────┴──────────────┐ │
│  │ 线程安全    │  │ 对话持久化 │  │ SSHClient (paramiko)          │ │
│  └────────────┘  └───────────┘  │ ssh_execute / ssh_interactive  │ │
│                                  └──────────┬───────────────────┘ │
└──────────────────────────────────────────────┼────────────────────┘
                                               │ SSH
                                               ▼
                                    ┌──────────────────┐
                                    │  目标终端           │
                                    │  执行命令、返回结果  │
                                    └──────────────────┘
```

**层级关系**：浏览器 ↔ FastAPI 主进程 ↔ Redis ↔ 子进程 ↔ SSH ↔ 目标终端

子进程内部主循环：TaskListener 从 Queue 取任务 → TaskPool 排队 → Dispatch Loop 按优先级调度 → ReAct Loop 多轮推理 → 事件入 Redis → SSE 推送浏览器。

对话以 JSONL 格式存储在 `.data/conversations/{operator}/{terminal}/{id}.jsonl`，终端注册记录持久化在 `.data/state/terminals.json`，服务重启自动恢复。

---

## 目录结构

```
├── main.py                  # FastAPI 主服务、进程管理、巡检、API 路由
├── ssh_client.py            # Paramiko SSH 工具类
├── redis_client.py          # Redis 封装（心跳、状态、SSE 流、跨终端通信）
├── utils.py                 # 日志、信号处理、环境变量、身份识别
├── requirements.txt         # Python 依赖
├── .env                     # 环境变量
│
├── config/
│   ├── __init__.py          # AI / Tavily 配置读写、context window 检测
│   ├── wizard.py            # 交互式配置引导
│   └── user_config.yaml     # 持久化用户配置
│
├── graph/
│   ├── agent_graph.py       # Agent 入口，组装工具 + ReActLoop + system prompt
│   ├── react_core.py        # ReAct 引擎核心（LLM 推理 + 工具调用循环）
│   ├── react_schema.py      # 数据模型（Tool、ToolCall、StreamEvent、AgentState）
│   ├── react_memory.py      # 对话记忆（JsonlBackend、ContextWindow、Memory）
│   ├── task_queue_plugin.py # 多任务队列（TaskPool、TaskListener、Dispatch）
│   ├── agent_logger.py      # Agent 调试日志（JSONL）
│   └── tools/
│       ├── __init__.py      # build_tools() 工具组装
│       ├── ssh_tools.py     # ssh_execute、ssh_interactive
│       ├── hub_tools.py     # list_terminals、get_terminal_info
│       ├── file_read_tools.py    # read_file、read_uploaded_files
│       ├── tavily_tools.py       # web_search
│       └── inter_terminal_tools.py  # send_to_terminal
│
├── static/
│   └── index.html           # 前端 SPA (Dashboard)
│
├── tests/                   # 测试脚本
│
└── .data/                   # 运行时数据（不提交 Git）
    ├── state/terminals.json # 终端持久化记录
    ├── conversations/       # 对话历史 JSONL
    └── logs/                # Agent 调试日志
```

---

## API 接口

| 方法 | 路径 | 说明 |
|------|------|------|
| `POST` | `/register` | 注册新终端 |
| `POST` | `/execute` | 向终端下发指令 |
| `GET` | `/status` | 查询所有终端状态 |
| `POST` | `/unregister` | 注销终端 |
| `POST` | `/terminals/{tid}/reconnect` | 重连 SSH 失败的终端 |
| `POST` | `/terminal/{tid}/replace` | 替换终端（迁移对话 + 注销旧终端） |
| `GET` | `/stream/{tid}` | SSE 流式事件 |
| `GET` | `/stream/{tid}/head` | 获取事件流游标位置（断线重连用） |
| `GET` | `/terminals/{tid}/tasks` | 查询终端任务池 |
| `GET` | `/conversations` | 列出对话 |
| `POST` | `/conversations` | 创建新对话 |
| `DELETE` | `/conversations/{cid}` | 删除对话 |
| `GET` | `/conversations/{cid}/messages` | 获取对话历史 |
| `GET` | `/conversations/{cid}/token-usage` | 获取 token 使用统计 |
| `POST` | `/inter_terminal/send` | 跨终端发送消息 |
| `GET` | `/inter_terminal/response/{correlation_id}` | 查询跨终端响应 |
| `POST` | `/upload/{tid}` | 上传文件至终端 |
| `PUT` | `/config/thinking` | 开关深度思考模式 |
| `GET` | `/config/thinking` | 查询深度思考状态 |
| `GET` | `/whoami` | 身份识别 |

---

## 配置项

### .env

| 变量 | 默认值 | 说明 |
|------|--------|------|
| `REDIS_HOST` | `127.0.0.1` | Redis 地址 |
| `REDIS_PORT` | `6379` | Redis 端口 |
| `REDIS_DB` | `0` | Redis 数据库 |
| `REDIS_PASSWORD` | (空) | Redis 密码 |
| `API_HOST` | `0.0.0.0` | API 监听地址 |
| `API_PORT` | `8000` | API 监听端口 |
| `SSH_CONNECT_TIMEOUT` | `10` | SSH 连接超时 (s) |
| `SSH_COMMAND_TIMEOUT` | `30` | SSH 命令超时 (s) |
| `HEARTBEAT_INTERVAL` | `3` | 心跳间隔 (s) |
| `TERMINAL_OFFLINE_TIMEOUT` | `10` | 离线判定超时 (s) |
| `AGENT_MAX_CONTEXT_TOKENS` | (自动检测) | 最大上下文 token 数 |
| `AGENT_KEEP_RECENT_MESSAGES` | `20` | 始终保留的最近消息数 |
| `LOG_LEVEL` | `INFO` | 日志级别 |

### config/user_config.yaml

| 键 | 说明 |
|------|------|
| `user.ai.provider` | AI 服务商 (openai / anthropic / local / custom) |
| `user.ai.api_key` | API 密钥 |
| `user.ai.model` | 模型名 |
| `user.ai.base_url` | 自定义 API 地址（留空用官方地址） |
| `user.ai.thinking` | 深度思考模式开关 |
| `user.tavily.api_key` | Tavily 网页搜索 API 密钥 |

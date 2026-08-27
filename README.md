<h1 align="center">Dynamic Evolutionary System</h1>

<p align="center"><strong>面向云原生智能应用的运行时动态演化框架</strong></p>

<p align="center">以微服务化 RAG 为应用载体，在 Kubernetes 与 Istio 之上完成资源、服务拓扑和数据流的可观测、自适应演化。</p>

<p align="center">
  <a href="./VERSION"><img alt="Version" src="https://img.shields.io/badge/version-v0.1.0-2563EB?style=flat-square"></a>
  <a href="https://github.com/ningshi01/Dynamic-Evolutionary-System/stargazers"><img alt="GitHub Stars" src="https://img.shields.io/github/stars/ningshi01/Dynamic-Evolutionary-System?style=flat-square&amp;logo=github"></a>
  <a href="https://github.com/ningshi01/Dynamic-Evolutionary-System/forks"><img alt="GitHub Forks" src="https://img.shields.io/github/forks/ningshi01/Dynamic-Evolutionary-System?style=flat-square&amp;logo=github"></a>
  <a href="https://github.com/ningshi01/Dynamic-Evolutionary-System/issues"><img alt="GitHub Issues" src="https://img.shields.io/github/issues/ningshi01/Dynamic-Evolutionary-System?style=flat-square&amp;logo=github"></a>
  <a href="https://github.com/ningshi01/Dynamic-Evolutionary-System/commits/main"><img alt="Last Commit" src="https://img.shields.io/github/last-commit/ningshi01/Dynamic-Evolutionary-System/main?style=flat-square&amp;logo=git"></a>
  <a href="https://kubernetes.io/"><img alt="Kubernetes Native" src="https://img.shields.io/badge/Kubernetes-native-326CE5?style=flat-square&amp;logo=kubernetes&amp;logoColor=white"></a>
  <a href="https://istio.io/"><img alt="Istio Enabled" src="https://img.shields.io/badge/Istio-enabled-466BB0?style=flat-square&amp;logo=istio&amp;logoColor=white"></a>
  <a href="https://www.python.org/"><img alt="Python 3.9+" src="https://img.shields.io/badge/Python-3.9%2B-3776AB?style=flat-square&amp;logo=python&amp;logoColor=white"></a>
</p>

<p align="center">
  <a href="#项目综述">项目综述</a> ·
  <a href="#系统架构">系统架构</a> ·
  <a href="#核心能力">核心能力</a> ·
  <a href="#快速开始">快速开始</a> ·
  <a href="./docs/DEPLOYMENT_GUIDE.md">部署手册</a>
</p>

## 项目综述

Dynamic Evolutionary System 是一个面向云原生软件系统的动态演化实验平台。项目当前以内嵌的检索增强生成（RAG）系统作为工作负载，将 API 网关、文件处理、文档解析、向量检索、重排序和模型推理拆分为独立微服务；在此之上，由预测服务、DAG 分析服务、Kubernetes 自动伸缩与 Istio 流量治理共同组成演化控制面。

项目关注的不是单次离线调参，而是运行期间的闭环：采集指标与拓扑，识别瓶颈或结构风险，生成调整策略，再将策略作用到副本、资源配额和服务网格规则。当前实现覆盖三类主要演化能力：

- **资源演化**：结合 Kubernetes HPA/VPA、Prometheus 指标与 Prophet 预测，对服务副本和资源请求进行调整。
- **拓扑演化**：分析关键路径、过长调用链和环路，并通过 Istio VirtualService、DestinationRule 与 EnvoyFilter 实施治理策略。
- **数据流演化**：围绕检索、重排序、语义缓存和多模型路由优化 RAG 请求链路。

> [!IMPORTANT]
> 当前版本是研究与工程原型。仓库中的部分镜像地址、GPU 调度和集群参数来自实验环境，部署到其他集群前必须完成镜像、存储、命名空间和可观测性配置适配。

## 系统架构

```mermaid
flowchart LR
    Client[客户端] --> Gateway[API Gateway]

    subgraph DataPlane[应用数据面]
        Gateway --> FileService[File Service]
        Gateway --> Parser[Parser Service]
        Gateway --> Retriever[Retriever Service]
        FileService --> MinIO[(MinIO)]
        Parser --> MinIO
        Retriever --> Embedding[Embedding]
        Retriever --> Reranker[Reranker]
        Retriever --> LLM[LLM / LLM Big]
        Retriever --> Milvus[(Milvus)]
        Milvus --> MinIO
    end

    subgraph EvolutionPlane[动态演化控制面]
        Prometheus[(Prometheus)] --> Predict[Predict Service]
        Prometheus --> DAG[DAG Analyzer & UI]
        Predict --> Autoscaling[Kubernetes HPA / Workload]
        DAG --> MeshPolicy[Istio Routing & Resilience]
    end

    DataPlane -. 指标与调用关系 .-> Prometheus
    Autoscaling -. 副本与资源调整 .-> DataPlane
    MeshPolicy -. 流量与拓扑策略 .-> DataPlane
```

系统由两条相互反馈的链路组成：

1. **RAG 请求链路**负责文档入库、向量检索、重排序和生成式回答。
2. **动态演化链路**从 Prometheus 与 Kubernetes 获取运行状态，通过预测和拓扑分析生成资源或网格策略。

## 核心能力

| 能力 | 观测信号 | 执行动作 | 主要实现 |
| --- | --- | --- | --- |
| 资源预测与弹性伸缩 | CPU、GPU、QPS、时序趋势 | 调整 HPA、Deployment 副本或资源请求 | `predict/`、各服务 HPA、`parser/parser-vpa.yaml` |
| 关键路径分析 | 服务调用关系、P95 延迟、错误率 | 识别瓶颈并生成资源倾斜建议 | `dag/` |
| 长链与环路治理 | 调用深度、DAG 环路、异常链路 | 应用超时、重试、熔断与链深限制 | `dag/`、`setting4istio/` |
| 自适应 RAG 编排 | 检索分数、查询复杂度、缓存命中 | 语义缓存、重排序、多模型路由 | `rag-main/` |
| 可观测化展示 | Prometheus 与 Kubernetes 状态 | 展示拓扑、演化日志和分析结果 | `dag/index.html`、`dag/dag_main.py` |

## 服务组成

| 模块 | 职责 | 默认服务名 |
| --- | --- | --- |
| `api/` | 对外统一 API，编排文件与 RAG 请求 | `api-service` |
| `fileservice/` | 文件上传、下载与删除 | `fileservice-service` |
| `parser/` | 从 MinIO 读取并切分文档 | `parser-service` |
| `rag-main/` | 检索、重排序、语义缓存和 LLM 编排 | `retriever-service` |
| `embedding/` | 文本向量化模型服务 | `embedding-service` |
| `reranker/` | 候选文档重排序 | `reranker-service` |
| `llm/`、`llm-big/` | 小模型与大模型推理入口 | `llm-service` |
| `milvus/` | 向量存储与检索 | `milvus-service` |
| `minio/` | 文档与 Milvus 对象存储 | `minio-service` |
| `predict/` | Prometheus 时序预测与资源演化 | `predict-service` |
| `dag/` | 拓扑分析、策略下发与可视化页面 | `dag-ui` |
| `setting4istio/` | 网关、路由、熔断、长链和追踪配置 | Istio CRD |

## 快速开始

```bash
git clone https://github.com/ningshi01/Dynamic-Evolutionary-System.git
cd Dynamic-Evolutionary-System
kubectl cluster-info
```

默认 Kubernetes 命名空间为 `act-test`。在应用清单前，需要准备可用的容器镜像仓库、默认 StorageClass；模型服务还需要 NVIDIA GPU 与设备插件，动态演化模块需要 Istio 和 Prometheus。

完整的镜像构建、部署顺序、HPA/VPA、Istio、DAG、Predict、API 验收与故障排查步骤，请阅读：

### [部署与操作手册 →](./docs/DEPLOYMENT_GUIDE.md)

## API 概览

API Gateway 提供统一入口，核心接口如下：

| 方法 | 路径 | 说明 |
| --- | --- | --- |
| `POST` | `/collections` | 创建知识库 |
| `DELETE` | `/collections/{collection_name}` | 删除知识库 |
| `POST` | `/add_file_to_collection` | 上传、解析并写入知识库 |
| `POST` | `/chat/completions` | 以 OpenAI Chat Completions 风格执行 RAG 问答 |

请求示例和端口转发方式收录在[部署与操作手册](./docs/DEPLOYMENT_GUIDE.md#api-验收)中。

## 仓库结构

```text
.
├── api/                 # API Gateway
├── fileservice/         # MinIO 文件服务
├── parser/              # 文档解析与 VPA 示例
├── rag-main/            # RAG 检索编排核心
├── embedding/           # Embedding 模型服务
├── reranker/            # Reranker 模型服务
├── llm/                 # 基础 LLM 服务
├── llm-big/             # 大模型配置
├── minio/               # 对象存储
├── milvus/              # 向量数据库
├── predict/             # 预测式资源演化
├── dag/                 # 拓扑分析与可视化
├── setting4istio/       # Istio 治理策略
├── simulate_mock/       # 流量模拟器
├── send_test/           # 请求与测试样例
└── docs/                # 项目文档
```

## 文档导航

- [部署与操作手册](./docs/DEPLOYMENT_GUIDE.md)
- [Parser VPA 配置说明](./parser/VPA-README.md)
- [Predict 指标查询参考](./predict/help.md)
- [Istio 策略清单](./setting4istio/)

## 项目状态

- [x] 完成 RAG 核心服务拆分与 Kubernetes 清单
- [x] 提供 CPU/GPU HPA 与 Parser VPA 示例
- [x] 提供基于 Prometheus 与 Prophet 的预测式资源调整
- [x] 提供关键路径、长链和环路分析及 Istio 策略下发
- [ ] 移除实验环境专用镜像与配置，形成可移植发行包
- [ ] 补充 CI、端到端测试和可复现基准数据
- [ ] 建立正式 Release、变更日志与兼容性矩阵

## 参与贡献

欢迎通过 [Issues](https://github.com/ningshi01/Dynamic-Evolutionary-System/issues) 报告问题或提出设计建议。提交 Pull Request 前，请尽量说明测试环境、Kubernetes/Istio 版本、涉及的命名空间以及验证命令，便于复现和评审。

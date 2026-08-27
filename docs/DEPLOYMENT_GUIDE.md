# 部署与操作手册

本文档承接原 README 中的安装与操作内容，覆盖环境准备、镜像适配、基础服务、RAG 应用、Istio、动态演化模块、HPA/VPA、API 验收与故障排查。

[← 返回项目主页](../README.md)

> [!NOTE]
> 除非特别说明，命令都在仓库根目录执行，默认命名空间为 `act-test`。

## 1. 部署前检查

### 1.1 基础依赖

- 可访问的 Kubernetes 集群与 `kubectl`
- Docker 或其他兼容的容器构建工具
- 集群节点可访问的镜像仓库
- 可动态供应 PVC 的默认 StorageClass
- Metrics Server，用于基于 CPU/内存的 HPA
- Istio 与 Prometheus，用于服务网格和动态演化分析
- NVIDIA GPU、驱动及 NVIDIA Device Plugin，用于 Embedding、Reranker 与 LLM 服务
- VPA 组件，仅在启用 `parser/parser-vpa.yaml` 时需要

先确认当前连接的集群，避免把清单应用到错误环境：

```bash
kubectl config current-context
kubectl cluster-info
kubectl get nodes -o wide
kubectl get storageclass
```

### 1.2 已知的环境相关配置

当前仓库仍保留部分实验环境配置，部署前必须检查：

1. 多个清单使用 `gpu-harbor.act.buaa.edu.cn` 等私有镜像地址。
2. `minio/minio-deployment.yaml` 包含示例凭据，不应直接用于生产环境。
3. GPU 服务请求 `nvidia.com/gpu: 1`，无 GPU 节点时会保持 `Pending`。
4. DAG 默认访问 `prometheus.istio-system.svc.cluster.local:9090`。
5. `llm/` 与 `llm-big/` 默认创建同名的 `llm-service`，通常应二选一；若同时部署，需要修改 Deployment、Service 和上游环境变量。

列出所有待确认的镜像：

```bash
rg -n "image:" -g "*.yaml"
```

如果系统没有安装 ripgrep，请手动检查各目录下的 `*-deployment.yaml`。

## 2. 准备命名空间与服务网格

创建项目默认命名空间：

```bash
kubectl create namespace act-test --dry-run=client -o yaml | kubectl apply -f -
```

如果需要把应用接入 Istio，在创建工作负载前启用自动注入：

```bash
kubectl label namespace act-test istio-injection=enabled --overwrite
```

确认 Istio CRD 与控制面可用：

```bash
kubectl get crd virtualservices.networking.istio.io
kubectl get pods -n istio-system
```

如果暂时不使用服务网格，可以跳过标签和 `setting4istio/`，但 DAG 的拓扑、延迟和演化分析将缺少 Istio 指标。

## 3. 准备镜像与凭据

### 3.1 构建本地服务镜像

以下示例使用 Bash/Git Bash 环境变量。将仓库地址替换为集群可拉取的实际地址：

```bash
export REGISTRY="registry.example.com/dynamic-evolution"
export TAG="v0.1.0"

docker build -t "${REGISTRY}/rag-api-gateway:${TAG}" -f api/api.Dockerfile api
docker build -t "${REGISTRY}/minio-fileservice:${TAG}" -f fileservice/fileservice.Dockerfile fileservice
docker build -t "${REGISTRY}/minio-parser:${TAG}" -f parser/parser.Dockerfile parser
docker build -t "${REGISTRY}/rag-retriever:${TAG}" -f rag-main/retriever.Dockerfile rag-main
docker build -t "${REGISTRY}/predict-service:${TAG}" -f predict/predict.dockerfile predict
docker build -t "${REGISTRY}/rag-dag:${TAG}" -f dag/Dockerfile dag
docker build -t "${REGISTRY}/request-simulator:${TAG}" -f simulate_mock/simulate.Dockerfile simulate_mock
```

推送镜像：

```bash
docker push "${REGISTRY}/rag-api-gateway:${TAG}"
docker push "${REGISTRY}/minio-fileservice:${TAG}"
docker push "${REGISTRY}/minio-parser:${TAG}"
docker push "${REGISTRY}/rag-retriever:${TAG}"
docker push "${REGISTRY}/predict-service:${TAG}"
docker push "${REGISTRY}/rag-dag:${TAG}"
docker push "${REGISTRY}/request-simulator:${TAG}"
```

把对应 YAML 中的 `image:` 更新为新地址。Embedding、Reranker 和 LLM 使用 vLLM 或兼容模型服务镜像，还需要同步核对模型名称、启动参数、CUDA 与 GPU 架构，不能只替换仓库域名。

### 3.2 MinIO 凭据

部署前修改 `minio/minio-deployment.yaml` 中 `minio-secret` 的示例值。使用随机且足够长的 Access Key 与 Secret Key，并确保 `fileservice/`、`parser/` 和 `milvus/` 使用相同凭据来源。

不要把真实生产凭据提交到 Git。

### 3.3 Hugging Face Token

模型清单通过 `hf-token-secret` 读取 Token。不要把 Token 写入 YAML：

```bash
kubectl create secret generic hf-token-secret \
  --namespace act-test \
  --from-literal=token="${HF_TOKEN}" \
  --dry-run=client -o yaml | kubectl apply -f -
```

### 3.4 私有镜像仓库

如果镜像仓库需要认证，创建 `imagePullSecret`，并把它加入相应 Deployment 的 `spec.template.spec.imagePullSecrets`：

```bash
kubectl create secret docker-registry registry-credentials \
  --namespace act-test \
  --docker-server="registry.example.com" \
  --docker-username="${REGISTRY_USER}" \
  --docker-password="${REGISTRY_PASSWORD}"
```

## 4. 部署基础数据服务

### 4.1 MinIO

`minio/minio-deployment.yaml` 会创建命名空间、Secret、Deployment 和 Service：

```bash
kubectl apply -f minio/minio-deployment.yaml
kubectl rollout status deployment/minio-deployment -n act-test --timeout=180s
kubectl get service minio-service -n act-test
```

### 4.2 Milvus

Milvus 清单包含 etcd、PVC、Milvus Standalone 与 Service：

```bash
kubectl apply -f milvus/milvus-deployment.yaml
kubectl get pods -n act-test -l app=milvus-etcd
kubectl get pods -n act-test -l app=milvus-standalone
kubectl logs -n act-test -l app=milvus-standalone --tail=100
```

默认端口：

- `19530`：Milvus gRPC
- `9091`：Milvus HTTP/健康检查

## 5. 部署 RAG 应用

### 5.1 文件与解析服务

```bash
kubectl apply -f fileservice/fileservice-deployment.yaml
kubectl apply -f parser/parser-deployment.yaml

kubectl rollout status deployment/fileservice-deployment -n act-test --timeout=180s
kubectl rollout status deployment/parser-deployment -n act-test --timeout=180s
```

### 5.2 模型服务

先确认 GPU 资源：

```bash
kubectl get nodes -o custom-columns=NAME:.metadata.name,GPU:.status.allocatable.nvidia\\.com/gpu
```

部署 Embedding、Reranker，并在 `llm/` 与 `llm-big/` 中选择一个 LLM 配置：

```bash
kubectl apply -f embedding/embedding-deployment.yaml
kubectl apply -f reranker/reranker-deployment.yaml
kubectl apply -f llm/llm-deployment.yaml
```

如需使用大模型配置，用下列命令替代最后一条命令：

```bash
kubectl apply -f llm-big/llm-deployment-big.yaml
```

模型首次启动可能需要下载权重。观察 Pod、事件和日志：

```bash
kubectl get pods -n act-test -w
kubectl get events -n act-test --sort-by=.lastTimestamp
kubectl logs -n act-test deployment/embedding-deployment --tail=100
kubectl logs -n act-test deployment/llm-deployment --tail=100
```

### 5.3 Retriever 与 API Gateway

```bash
kubectl apply -f rag-main/retriever-deployment.yaml
kubectl apply -f api/api-deployment.yaml

kubectl rollout status deployment/retriever-deployment -n act-test --timeout=300s
kubectl rollout status deployment/api-deployment -n act-test --timeout=180s
```

检查整体状态：

```bash
kubectl get deployments,pods,services -n act-test
```

## 6. 配置 Istio 治理策略

Istio 清单包含入口网关、超时、重试、连接池、熔断、长链限制和多模型路由。确认 CRD 已安装后应用：

```bash
kubectl apply -f setting4istio/gateway_v0.yaml
kubectl apply -f setting4istio/llm-destinationrule.yaml
kubectl apply -f setting4istio/llm-virtualservice.yaml
kubectl apply -f setting4istio/cycle-destinationrules.yaml
kubectl apply -f setting4istio/chain-depth-envoyfilter.yaml
kubectl apply -f setting4istio/chain-aggregation-virtualservice.yaml
```

`setting4istio/tracing.yaml` 是 IstioOperator 覆盖配置，并假定 `istio-system` 中存在 Jaeger OTLP Collector。需要重新配置控制面时使用：

```bash
istioctl install -f setting4istio/tracing.yaml
```

确认配置已被接受：

```bash
kubectl get gateway,virtualservice,destinationrule -n act-test
kubectl get envoyfilter -n act-test
istioctl analyze -n act-test
```

如果命名空间是在工作负载启动后才启用 Sidecar 注入，需要重启 Deployment：

```bash
kubectl rollout restart deployment -n act-test
```

## 7. 部署动态演化模块

### 7.1 Predict

Predict 通过 ServiceAccount 读取并修改 Deployment/HPA。先应用 RBAC，再部署服务：

```bash
kubectl apply -f predict/account-pod-manager.yaml
kubectl apply -f predict/predict-deployment.yaml
kubectl rollout status deployment/predict-deployment -n act-test --timeout=180s
```

当前实现默认查询 `prometheus.istio-system.svc.cluster.local:9090`，目标命名空间为 `act-test`。如集群中的 Prometheus 地址不同，需要先修改 `predict/predict-main.py` 并重新构建镜像。

### 7.2 DAG 分析与可视化

`dag/dag-deployment.yaml` 没有固定 `metadata.namespace`，必须显式指定 `-n act-test`：

```bash
kubectl apply -n act-test -f dag/dag-deployment.yaml
kubectl rollout status deployment/dag-ui -n act-test --timeout=180s
kubectl port-forward -n act-test service/dag-ui 8080:80
```

在浏览器访问 `http://localhost:8080`。DAG 服务会读取 Prometheus、Kubernetes 工作负载与 Istio CRD；第三、第四类分析页面依赖对应的 Istio 指标和 RBAC 权限，只有基础页面有数据通常意味着 Prometheus 指标或网格注入不完整。

## 8. 配置自动伸缩

### 8.1 CPU HPA

以下 HPA 依赖 Metrics Server，并要求目标 Deployment 已配置 `resources.requests.cpu`：

```bash
kubectl apply -f api/api-hpa.yaml
kubectl apply -f fileservice/fileservice-hpa.yaml
kubectl apply -f parser/parser-hpa.yaml
kubectl apply -f rag-main/retriever-hpa.yaml

kubectl get hpa -n act-test
kubectl top pods -n act-test
```

### 8.2 LLM GPU HPA

`llm/llm-hpa.yaml` 是实验配置。标准 Metrics Server 不提供 GPU 利用率；启用前需要 NVIDIA/DCGM Exporter 和能把 GPU 指标暴露给 Kubernetes HPA 的指标适配器，并核对清单中的指标名。

```bash
kubectl apply -f llm/llm-hpa.yaml
kubectl describe hpa llm-hpa -n act-test
```

若 `TARGETS` 长期显示 `<unknown>`，不要继续提高副本上限，应先修复指标链路。

### 8.3 Parser VPA

VPA 不是 Kubernetes 默认内置组件。安装 VPA 后再应用：

```bash
kubectl apply -f parser/parser-vpa.yaml
kubectl get vpa -n act-test
kubectl describe vpa parser-vpa -n act-test
```

当前 VPA 使用 `Auto`，同时控制 CPU 与内存；而 Parser HPA 也使用 CPU。生产或稳定性测试中建议让 VPA 仅提供推荐值，或只控制内存，避免两个控制器围绕同一 CPU 信号相互影响。更多说明见 [Parser VPA 配置说明](../parser/VPA-README.md)。

## 9. API 验收

把本地 `8000` 端口转发到 API Gateway：

```bash
kubectl port-forward -n act-test service/api-service 8000:80
```

### 9.1 创建知识库

```bash
curl -X POST http://127.0.0.1:8000/collections \
  -H "Content-Type: application/json" \
  -d '{"collection_name":"demo_kb"}'
```

### 9.2 上传并写入知识库

```bash
curl -X POST http://127.0.0.1:8000/add_file_to_collection \
  -F "file=@./test.txt" \
  -F "collection_name=demo_kb" \
  -F "create_collection_if_not_exists=true"
```

### 9.3 RAG 问答

```bash
curl -N -X POST http://127.0.0.1:8000/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model":"demo_kb",
    "messages":[{"role":"user","content":"请概括文档的核心内容"}],
    "stream":true
  }'
```

### 9.4 删除知识库

```bash
curl -X DELETE http://127.0.0.1:8000/collections/demo_kb
```

## 10. 运行状态与日志

```bash
kubectl get pods -n act-test -o wide
kubectl get events -n act-test --sort-by=.lastTimestamp
kubectl logs -n act-test deployment/api-deployment --tail=200
kubectl logs -n act-test deployment/retriever-deployment --tail=200
kubectl logs -n act-test deployment/predict-deployment --tail=200
kubectl logs -n act-test deployment/dag-ui --tail=200
```

检查 Sidecar 是否注入：

```bash
kubectl get pods -n act-test -o jsonpath='{range .items[*]}{.metadata.name}{"\t"}{.spec.containers[*].name}{"\n"}{end}'
```

## 11. 常见问题

### `ImagePullBackOff`

- 确认 YAML 中的镜像不再指向无权限的实验仓库。
- 在集群节点验证镜像仓库 DNS、网络和证书。
- 检查 `imagePullSecrets` 是否位于 `act-test` 命名空间并已绑定到 Pod。

### GPU Pod 一直 `Pending`

- 使用 `kubectl describe pod -n act-test <pod-name>` 查看调度事件。
- 确认节点存在 `nvidia.com/gpu` 可分配资源。
- 核对 CUDA、驱动、Device Plugin 与模型镜像兼容性。

### PVC 一直 `Pending`

- 检查是否存在默认 StorageClass。
- 如集群没有默认存储类，在各 PVC 中显式设置 `storageClassName`。

### HPA 显示 `<unknown>`

- CPU HPA：检查 Metrics Server、`kubectl top pods` 与容器 CPU requests。
- GPU HPA：检查 DCGM Exporter、自定义指标适配器和指标名称。

### DAG 页面无拓扑或分析数据

- 确认应用 Pod 已注入 `istio-proxy`。
- 确认 Prometheus Service 地址与 `PROMETHEUS_URL` 一致。
- 在 Prometheus 中检查 `istio_requests_total` 与请求时延指标是否存在。
- 检查 `dag-sa` 对 Pods、Deployments 和 Istio CRD 的权限。
- 跨设备访问时不要使用访问者电脑的 `localhost`；应使用可路由的 LoadBalancer/Ingress 地址，或在各自电脑建立端口转发。

### `LoadBalancer` 长期没有外部 IP

裸机或不提供云负载均衡器的集群通常不会自动分配外部 IP。可使用 `kubectl port-forward`，或安装并配置 MetalLB/Ingress Controller。

## 12. 安全与生产化提示

- 替换所有默认密码、测试 Token 和私有镜像地址。
- 限制 Predict 与 DAG ServiceAccount 的 RBAC 权限范围。
- 为外部入口配置 TLS、认证、限流和 NetworkPolicy。
- 为 MinIO、Milvus 和模型缓存配置持久化、备份与容量告警。
- 固定镜像版本或 Digest，避免在生产环境使用 `latest`。
- 在提交前检查 YAML、日志和示例文件中是否包含 kubeconfig、证书或访问令牌。

## 13. 清理资源

删除工作负载前先确认当前上下文和命名空间。保留数据时不要删除 PVC：

```bash
kubectl config current-context
kubectl delete -n act-test -f dag/dag-deployment.yaml
kubectl delete -f predict/predict-deployment.yaml
kubectl delete -f predict/account-pod-manager.yaml
kubectl delete -f api/api-deployment.yaml
kubectl delete -f rag-main/retriever-deployment.yaml
```

MinIO 与 Milvus PVC 包含持久数据，应根据备份和保留策略单独处理。

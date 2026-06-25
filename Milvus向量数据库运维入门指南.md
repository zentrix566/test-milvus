# Milvus 向量数据库运维入门指南

> 基于生产环境集群 `default` 数据库的实地调研整理  
> 核心集合：`ai_video_struct_video_search`、`image_video_search_clip_vit_base_patch16`、`face_lib` 等

---

## 一、向量数据库基础认知

### 1.1 Milvus 是什么？
Milvus 是一个**专门的向量相似性搜索引擎**，不是传统的关系型数据库。

- **传统数据库**（MySQL/PostgreSQL）：存文字、数字，查精确匹配（`id=123`）
- **向量数据库**（Milvus）：存"数学指纹"（高维浮点数数组），查**最相似的**（TopK 近似最近邻）

### 1.2 核心概念对照

| Milvus 概念 | 传统数据库类比 | 含义 |
|------------|--------------|------|
| **Collection（集合）** | 表（Table） | 存储一类数据的容器 |
| **Entity（实体）** | 行（Row） | 一条记录，包含标量字段 + 向量字段 |
| **Field（字段）** | 列（Column） | 分标量字段（Int/Varchar）和向量字段（FloatVector） |
| **Index（索引）** | 索引 | 对向量字段必须建索引，否则无法做 ANN 搜索 |
| **Partition（分区）** | 分区表 | 逻辑上的数据切分，便于管理和查询过滤 |
| **Segment（数据段）** | 数据文件块 | Milvus 自动切分的物理存储单元，后台自动合并（Compaction） |
| **Load/Release** | 加载到内存/卸载 | 集合必须 Load 到内存才能被查询；Release 后释放内存，查不了 |

---

## 二、生产环境集群概览

当前集群在 `default` 数据库下，包含以下核心业务集合：

| 集合名 | 数据量 | 业务含义 | 备注 |
|--------|--------|---------|------|
| `ai_video_struct_video_search` | 17.6 万 | AI 视频结构化后可搜索的信息 | 多租户（lesseeId） |
| `face_lib` | 20.5 万 | **人脸特征库** | 敏感个人信息，受法律严格约束 |
| `image_enc...` | 14.6 万 | 图像编码/特征向量 | |
| `image_titl...` | 14.6 万 | 图像标题相关向量 | |
| `image_video_search_clip_vit_base_patch16` | **984 万** | 视频关键帧的 CLIP 视觉向量 | **核心资产库** |
| `text_video_...` | 17.6 万 | 文本-视频关联向量 | 支持文本搜视频 |

> 绿点表示集合已加载到内存，对外提供查询服务。

---

## 三、核心资产库详解：`image_video_search_clip_vit_base_patch16`

### 3.1 命名解析（直接暴露技术栈）

| 字段 | 含义 |
|------|------|
| `image_video_search` | 业务：以图搜视频 / 视频帧搜索 |
| `clip` | 使用 **OpenAI CLIP** 模型做向量化 |
| `vit_base_patch16` | 视觉编码器型号：ViT-B/16 |
| 数据量 | **984 万条** |

### 3.2 Schema 结构

这个集合存的是**视频关键帧**的元数据 + 向量：

| 字段 | 类型 | 说明 |
|------|------|------|
| `id` | VarChar(90) | 主键 |
| `video_id` | VarChar(90) | 视频唯一标识 |
| `title` | VarChar(3000) | 视频标题 |
| `lesseeId` | VarChar(90) | **租户 ID**（多租户业务） |
| `libId` | VarChar(90) | 库 ID |
| `product_name` | VarChar(90) | 产品/业务线 |
| `url` | VarChar(1000) | 视频/封面链接地址 |
| `pub_time` | VarChar(90) | 发布时间 |
| `create_time` | VarChar(90) | 入库时间 |
| `channelType` | Int64 | 频道/渠道类型，用于过滤搜索 |
| `embedding` | **FloatVector(512)** | **核心：CLIP 模型输出的 512 维视觉向量** |

### 3.3 关键发现：一个视频 = 多帧 = 多行记录

集合中 `video_id` 会大量重复。系统逻辑是：
1. 从视频中每隔几秒抽取关键帧
2. 每一帧调用 CLIP 生成 512 维向量
3. 每一帧作为一条独立记录存入
4. 用 `video_id` 关联"哪些行属于同一个视频"

**对运维的影响：**
- **存储膨胀**：984 万条记录实际可能只对应几万~几十万条视频
- **查询去重**：业务方搜图时，TopK 结果可能出现同一视频的多个帧，上层需做去重
- **写入压力**：视频入库伴随批量写入，对 Segment 合并策略有影响

### 3.4 向量搜索参数解读

| 参数 | 当前值 | 含义与风险 |
|------|--------|-----------|
| 向量字段 | `embedding` | 512 维浮点向量 |
| 距离度量 | `IP`（内积） | 若向量已归一化，等价于余弦相似度 |
| `nprobe` | **1** | **极度追求速度、牺牲召回率**。只查 1 个倒排列表，容易漏数据 |
| 一致性 | `Bounded` | 允许毫秒级不一致，换取更高性能 |

> **运维建议**：在生产环境，`nprobe=1` 属于非常激进的配置。如果用户反馈"搜不到"，首先排查是否应提升到 `16`~`128`。

---

## 四、人脸库详解：`face_lib`

### 4.1 数据结构

| 字段 | 含义 |
|------|------|
| `id` | 每条人脸记录的唯一 ID |
| `person_id` | **人的唯一标识**（UUID）。同一个人多张脸，此字段相同 |
| `name` | 人名或业务标识（可能是工号/时间戳） |
| `create_time` | 入库时间 |
| `embedding` | 人脸特征向量（被隐藏的向量字段） |

### 4.2 核心特征
- 设计上是 **"一个人 → 多张人脸记录"**（正脸、侧脸、不同时期）
- 按 `person_id` 去重后，实际人数 **< 20.5 万**
- 截图显示 `create_time` 集中在 `2024-12-11`，说明是**批量导入**

---

## 五、运维核心关注点

### 5.1 健康状态（看绿点）
- 所有集合是否都已 Load（绿点）？
- 查询变慢时，首先检查是否被意外 `Release`（卸载）

### 5.2 索引健康度
- **向量字段必须建索引**才能做 ANN 搜索（HNSW、IVF_FLAT、IVF_PQ、AUTOINDEX 等）
- 如果索引缺失，查询会暴力全表扫描，极慢且耗资源
- 通过 Python SDK 查看索引类型和参数

### 5.3 数据段（Segments）
- 984 万数据的 Segment 数量如果超过几千个，说明 Compaction 没跟上
- Segment 过多会导致查询性能下降

### 5.4 多租户隔离
- `lesseeId` 字段表明是多租户业务
- 需确认是否配置了 Milvus RBAC 权限隔离
- 不同租户的数据在物理上混存，依赖查询时的 `filter` 做逻辑隔离

### 5.5 动态 Schema 风险
- 允许插入时临时加字段，无需提前定义
- 风险：字段类型冲突、存储膨胀、查询因字段不存在而失败

---

## 六、Attu 界面操作指南

### 6.1 查数据（只读，安全）
进入集合 **"数据"** Tab，在查询框输入过滤表达式：
```
title like "%江西%"
video_id == "d31984ee39e54985af85d80515236014"
channelType == 1
name == "丁中平"
```

### 6.2 做向量搜索（验证召回效果）
进入 **"向量搜索"** Tab：
1. 点击 **"生成随机向量"**
2. 调整 `nprobe`（建议从 `1` 改到 `16`）
3. 点击 **"搜索"**
4. 观察返回结果的 `distance`（相似度）和字段值

> 对比 `nprobe=1` 和 `nprobe=16` 的结果差异，可直观感受召回率变化。

### 6.3 看数据段
点击 **"数据段(Segments)"** Tab：
- Segment 数量过多（几千个以上）→ 需要关注 Compaction 策略

---

## 七、Python SDK 实战脚本

### 7.1 安装与连接
```bash
pip install pymilvus
```

```python
from pymilvus import connections, Collection, utility

# 连接集群（按实际环境修改）
connections.connect(
    alias="default",
    uri="http://你的milvus地址:19530",
    token="root:Milvus",  # 或 user="xxx", password="yyy"
    # db_name="default"
)

print("✅ 连接成功")
```

### 7.2 查看集合列表
```python
collections = utility.list_collections()
for c in collections:
    print(f"  - {c}")
```

### 7.3 查看表结构（Schema）
```python
col = Collection("image_video_search_clip_vit_base_patch16")

for field in col.schema.fields:
    print(f"字段: {field.name}, 类型: {field.dtype}")
```

### 7.4 查原始数据（只读）
```python
results = col.query(
    expr="id > 0",
    output_fields=["id", "video_id", "title", "lesseeId", "pub_time", "channelType"],
    limit=5
)

for r in results:
    print(f"video_id: {r['video_id']}, 标题: {r['title']}, 租户: {r['lesseeId']}")
```

### 7.5 向量搜索：以图搜视频
```python
# 1. 从库里抽一条向量当"query"
sample = col.query(
    expr='video_id == "d31984ee39e54985af85d80515236014"',
    output_fields=["embedding", "title", "video_id"],
    limit=1
)
query_vector = sample[0]["embedding"]
print(f"查询样本标题: {sample[0]['title']}")

# 2. 搜索相似 Top10
search_params = {
    "metric_type": "IP",
    "params": {"nprobe": 16}  # 比默认 1 更靠谱
}

results = col.search(
    data=[query_vector],
    anns_field="embedding",
    param=search_params,
    limit=10,
    output_fields=["title", "video_id", "lesseeId"],
    consistency_level="Bounded"
)

# 3. 打印结果
for hits in results:
    for hit in hits:
        print(f"  距离: {hit.distance:.4f} | "
              f"video_id: {hit.entity.get('video_id')} | "
              f"标题: {hit.entity.get('title')}")
```

### 7.6 人脸库 1:N 识别
```python
col_face = Collection("face_lib")

# 抽一条人脸向量
sample = col_face.query(
    expr='name == "丁中平"',
    output_fields=["embedding", "person_id", "name"],
    limit=1
)
face_vector = sample[0]["embedding"]

# 用人脸搜全库 Top10
results = col_face.search(
    data=[face_vector],
    anns_field="embedding",
    param={"metric_type": "IP", "params": {"nprobe": 16}},
    limit=10,
    output_fields=["name", "person_id", "create_time"]
)

for hits in results:
    for hit in hits:
        print(f"相似度: {hit.distance:.4f} | "
              f"姓名: {hit.entity.get('name')} | "
              f"person_id: {hit.entity.get('person_id')}")
```

### 7.7 运维巡检：状态与索引检查
```python
# 集合加载状态
state = utility.load_state("image_video_search_clip_vit_base_patch16")
print(f"加载状态: {state}")  # LoadState.Loaded / NotLoad / Loading

# 近似实体数（可能有延迟）
print(f"实体数(近似): {col.num_entities}")

# 查看索引参数
for idx in col.indexes:
    print(f"索引字段: {idx.field_name}, 参数: {idx.params}")

# 查看分区情况
for p in col.partitions:
    print(f"分区名: {p.name}, 数据量(近似): {p.num_entities}")
```

---

## 八、生产环境操作红线

### 8.1 安全操作（✅ 放心做）
| 操作 | 说明 |
|------|------|
| `col.query()` | 只读查询，无风险 |
| `col.search()` | 向量搜索，无风险 |
| `col.num_entities` | 查看近似数据量 |
| `utility.load_state()` | 查看加载状态 |
| `utility.list_collections()` | 查看集合列表 |

### 8.2 高危操作（⚠️ 谨慎/禁止）
| 操作 | 风险等级 | 后果 |
|------|---------|------|
| `col.load()` / `col.release()` | ⚠️ **高危** | 影响线上查询可用性 |
| `col.insert()` | ❌ **禁止** | 写入生产数据 |
| `col.delete()` | ❌ **禁止** | 删除生产数据 |
| `col.drop_index()` | ❌ **禁止** | 索引删除后查询会崩 |
| `utility.drop_collection()` | ❌ **灾难** | 整张表被物理删除 |
| `col.create_index()` | ❌ **危险** | 建索引会吃满 CPU/内存，可能打挂集群 |

> **原则**：生产环境只做只读操作。任何写入、删除、重建索引、卸载内存的操作，必须走正式的变更流程，在业务低峰期执行，并有回滚预案。

---

## 九、人脸数据合规特别提示

`face_lib` 存储的是**真实人脸信息**，在中国属于**敏感个人信息**，受《个人信息保护法》严格约束。

| ❌ 严禁 | ✅ 允许 |
|--------|--------|
| 批量导出数据到本地 | Attu 界面少量点查，用于技术调研 |
| 截图含人脸数据发到外部群/公网 | 在内部安全环境讨论技术问题 |
| 私自下载原始人脸图片 | 按公司正式流程申请后，在监管下操作 |
| 用人脸数据做个人实验/训练模型 | 纯统计类查询（总行数、去重人数、索引类型） |
| 复制数据到个人电脑/网盘 | 查询后及时清理本地缓存 |

**建议**：学习向量数据库技术原理时，优先使用 `image_video_search_clip_vit_base_patch16`（视频帧库）做实验，技术原理完全相同，**无人脸合规风险**。

---

## 十、常见运维排查思路

| 现象 | 排查方向 |
|------|---------|
| 查询变慢/超时 | 1. 集合是否被 Release（未加载）？<br>2. Segment 数量是否过多？<br>3. `nprobe` 是否被调得太大？<br>4. 集群内存/CPU 是否被打满？ |
| 用户反馈"搜不到" | 1. `nprobe` 是否太小（如 `1`）？<br>2. 索引是否健在？<br>3. 一致性级别是否为 `Eventually`（数据未同步）？ |
| 内存告警 | 1. 哪些集合被 Load 了？<br>2. `image_vi...` 984 万条是否占用了大量内存？<br>3. 是否可以按 Partition 加载而非全表加载？ |
| 数据量对不上 | 1. Milvus 的 `num_entities` 是近似值，有延迟<br>2. 是否刚做过 delete/compact？ |

---

## 附录：入门作业（推荐按顺序完成）

1. **连接集群**：用 Python `list_collections()` 确认和 Attu 左侧一致。
2. **查数据**：查看 `image_video_search...` 里 `video_id` 重复的规律（一个视频多少帧）。
3. **做向量搜索**：用库里的向量搜相似，对比 `nprobe=1` 和 `nprobe=16` 的结果差异。
4. **查看索引参数**：确认核心集合的索引类型（`HNSW`？`IVF_FLAT`？）和 `nlist`，评估 `nprobe` 是否合理。
5. **统计人脸库**：安全地统计 `face_lib` 的 `person_id` 去重数量，估算实际人数。

---

> 文档整理日期：2026-06-25  
> 适用环境：Milvus 2.x + Attu 可视化工具

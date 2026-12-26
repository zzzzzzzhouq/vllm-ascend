# FSAO A3 关键优化代码索引

## 关键优化总览

| 序号 | 优化内容 | 主要文件 | 关键代码行 | 核心作用 |
| --- | --- | --- | --- | --- |
| 1 | 连续命中合并为 run | `fused_sparse_attention_overlap_service_vector_mla.h` | `3454-3476`、`1187-1205` | 识别连续 Selection Cache slot，一次搬运多个 token，减少逐 token 搬运开销 |
| 2 | helper 握手与 MergeKv 分工 | `fused_sparse_attention_overlap_kernel_mla.h`、`fused_sparse_attention_overlap_service_vector_mla.h` | kernel `1012-1030`，service `4289-4377` | 目标核发布 credit，helper 完成 MergeKv 后用 done 回报，目标核确认后继续 |
| 3 | 不同核之间的流水掩盖 | `fused_sparse_attention_overlap_kernel_mla.h` | `820-848`、`1007-1034` | 用 cross-core flag 串起 AIC、AIV 和 helper，让搬运与计算重叠执行 |
| 4 | UB 直写 Selection Cache | `fused_sparse_attention_overlap_service_vector_mla.h` | `1373-1450`、调用点 `3558-3561`、mask `2726-2731` | 同一份 UB 数据同时写 merge GM 和 Selection Cache，减少中间结果读回及 scalar 回写 |
| 5 | 全部 AIV 子核参与选择更新 | `fused_sparse_attention_overlap_service_vector_mla.h` | `2493-2510` | 使用 `GetBlockNum() * 2` 分配 worker，扩大 Selection Cache 更新并行度 |

本文只保留汇报后最值得记忆的关键代码位置。行号以当前仓库文件为准，源码后续若继续插入代码，行号可能发生变化。

## 1. 连续命中合并为 run

### 代码位置

- 文件：`csrc/attention/fused_sparse_attention_overlap/op_kernel/arch22/fused_sparse_attention_overlap_service_vector_mla.h`
- 连续性判断和 run 扩展：`3454-3476`
- 实际批量搬运函数：`1187-1205`

### 关键代码

```cpp
int32_t runLen = 1;
while (cur + runLen < winCount &&
       slotBuf[cur + runLen] == slotBuf[cur] + runLen) {
    runLen++;
}

if (runLen >= 2) {
    CopyInSelectionKvRun(
        mte2Size, mte3Size, mergeMte3Idx, selectionTokenOffset, runLen);
    cur += runLen;
    continue;
}
```

### 简单说明

`slotBuf` 保存的是 TopK plan 解码后的 Selection Cache 逻辑 slot。代码检查相邻 token 对应的 slot 是否连续，连续时先得到 `runLen`，再调用 `CopyInSelectionKvRun` 一次搬运多个 token。函数内部把 `blockCount` 设置为 `tokenCount`，分别搬运 KV 和 RoPE 两路数据，因此减少了逐 token 的地址计算、参数准备和 DMA 调用。

连续 run 不能跨 Selection Cache block，分页布局下会先在 `3464-3470` 截断 run。run 不满足条件时，代码继续尝试 pair 搬运，再退回单 token 搬运。

## 2. helper 握手和 MergeKv 分工

### 代码位置

- 目标核和 helper 的执行顺序：`csrc/attention/fused_sparse_attention_overlap/op_kernel/arch22/fused_sparse_attention_overlap_kernel_mla.h:1012-1030`
- credit 发布和 helper 等待：`csrc/attention/fused_sparse_attention_overlap/op_kernel/arch22/fused_sparse_attention_overlap_service_vector_mla.h:4289-4337`
- done 回报和目标核等待：`csrc/attention/fused_sparse_attention_overlap/op_kernel/arch22/fused_sparse_attention_overlap_service_vector_mla.h:4341-4377`

### 关键代码

```cpp
// helper 核
vectorService.WaitHelperCredit(extraInfo0.loop);
vectorService.MergeKv(extraInfo0);
vectorService.SignalMergeDone(extraInfo0.loop);

// 目标核
vectorService.PublishHelperCredit(extraInfo0.loop);
vectorService.MergeKv(extraInfo0);
vectorService.WaitMergeDone(extraInfo0.loop);
vectorService.FixValidSize(extraInfo0);
```

### 简单说明

目标核先发布 credit，表示当前 MergeKv 分片已经可以处理。helper 轮询 credit，拿到对应轮次后，从 Selection Cache 或 host 搬 token 到 UB，完成 MergeKv，再写入目标核对应的 `kvMergeGm_`。

credit 写入的是 `loop + 1`，属于轮次编号，采用覆盖写，不是原子累加。done 则由 helper 使用 `SetAtomicAdd<int32_t>()` 写入，每个完成者加一。目标核等 done 数量达到预期后，再执行 `FixValidSize` 合并有效长度。

## 3. 不同核之间的流水掩盖

### 代码位置

- AIC、AIV、helper 的阶段切换：`csrc/attention/fused_sparse_attention_overlap/op_kernel/arch22/fused_sparse_attention_overlap_kernel_mla.h:1007-1034`
- AIC 与 AIV 的计算同步：`csrc/attention/fused_sparse_attention_overlap/op_kernel/arch22/fused_sparse_attention_overlap_kernel_mla.h:831-848`
- MM2 结果通知 AIV：`csrc/attention/fused_sparse_attention_overlap/op_kernel/arch22/fused_sparse_attention_overlap_kernel_mla.h:820-832`

### 关键代码

```cpp
// AIC 完成前一阶段后，AIV 才开始消费
CrossCoreWaitFlag(constInfo.syncV0C1);
ComputeMm1(extraInfo0);

// AIV 完成 MergeKv 后，通知后续阶段
CrossCoreSetFlag<ConstInfo::FUSED_SPARSE_ATTENTION_OVERLAP_SYNC_MODE2,
                PIPE_MTE3>(constInfo.syncV0C1);
```

### 简单说明

不同核不是串行等待全部工作结束，而是用 `CrossCoreWaitFlag` 和 `CrossCoreSetFlag` 传递阶段完成信号。AIC 计算当前阶段时，AIV 可以准备或搬运其他阶段的数据。AIV 完成 MergeKv 后通知后续计算继续，helper 又可以并行处理被分配的 MergeKv 分片。这样把计算、搬运和合并放进流水中，用前后任务的重叠来隐藏部分访存延迟。

## 4. UB 直写 Selection Cache

### 代码位置

- UB 直写函数：`csrc/attention/fused_sparse_attention_overlap/op_kernel/arch22/fused_sparse_attention_overlap_service_vector_mla.h:1373-1450`
- Merge GM 写入和直写调用：`csrc/attention/fused_sparse_attention_overlap/op_kernel/arch22/fused_sparse_attention_overlap_service_vector_mla.h:3558-3561`
- 窗口回写 mask：`csrc/attention/fused_sparse_attention_overlap/op_kernel/arch22/fused_sparse_attention_overlap_service_vector_mla.h:2726-2731`

### 关键代码

```cpp
CopyOutMrgeResult(
    mte2Size, mte3Size, s2StartGmOffset, mergeMte3Idx, runInfo);

FlushDirectSelectionUpdate(
    directUpdateDstSlot,
    directUpdateUbIdx,
    directUpdateCount,
    directCollectEnabled,
    mte3Size,
    mte2Size,
    mergeMte3Idx,
    directSelectionRow,
    batchCollected);
```

### 简单说明

Full KV miss 搬入 UB 后，同一份 UB 数据有两条用途。第一条路径写入 `kvMergeGm_`，供后续计算继续消费。第二条路径由 `FlushDirectSelectionUpdate` 直接写入 Selection Cache，避免再从 merge GM 读回后逐项计算地址和回写。

直写函数会根据 `updateDstSlot` 和 `updateUbIdx` 合并连续目标，把连续项设置为一个 `runLen`，再用一次 `DataCopyPad` 写回 KV 和 RoPE。完整 32-token 窗口才启用快速直写，尾窗或条件不满足时保留通用回写路径。窗口 mask 记录已经直写的窗口，让后续兜底回写跳过这些窗口。

## 5. 选择更新使用全部 AIV 子核

### 代码位置

- 文件：`csrc/attention/fused_sparse_attention_overlap/op_kernel/arch22/fused_sparse_attention_overlap_service_vector_mla.h`
- 函数：`RunAllCoreSelectionUpdate`
- 行号：`2493-2510`

### 关键代码

```cpp
uint32_t workerCount = GetBlockNum() * 2;
uint32_t workerIdx = (GetBlockIdx() / 2) * 2 + GetSubBlockIdx();

if (workerCount == 0 || workerIdx >= workerCount) {
    return;
}
```

### 简单说明

`GetBlockNum() * 2` 把每个 block 的两个 AIV 子核都纳入 worker 分配。不同 worker 根据 `workerIdx` 处理不同的 selection group，减少选择更新集中在少数子核上的瓶颈。

## 记忆版

可以把关键优化压缩成四句话：

1. 连续命中先扩展 `runLen`，再由 `CopyInSelectionKvRun` 一次搬多个 token。
2. 目标核发 credit，helper 做 MergeKv，helper 用 atomic done 回报，目标核确认后合并有效长度。
3. AIC、AIV 和 helper 通过 cross-core flag 与 credit/done 协同，把搬运和计算放进流水。
4. Full KV miss 的 UB 数据同时写 merge GM 和 Selection Cache，减少中间结果读回及逐项 scalar 回写。


# fused_sparse_attention_overlap A3（arch22）优化实现说明

## 1. 摘要

`fused_sparse_attention_overlap` 把 DSA 稀疏注意力和 KV offload 融合到一个算子中。上游 Lightning Indexer 已经完成 TopK 选择。本算子比较 TopK 与 Selection Cache，命中项读缓存， 未命中项读宿主内存 Full KV，随后 MergeKv 拼接连续 KV，执行 QKᵀ、softmax、AV，最后把新 KV 和驻留状态写回 Selection Cache。

本次 A3（arch22）优化对应 PR `vllm-project/vllm-ascend#20927`，来源分支 `dsa-a3-opt-only`，提交 `f5120891d`。改动只涉及三个文件， `fused_sparse_attention_overlap_tiling.cpp` 为 `+6/-0`， `fused_sparse_attention_overlap_kernel_mla.h` 约 `+196/-43`， `fused_sparse_attention_overlap_service_vector_mla.h` 约 `+816/-41`。 arch35、15 参数算子 schema、注意力数学均未改动。总体方法是**不改语义，只改访存执行方式**， 用新增快速路径覆盖常见形态，条件不满足时回到原路径。

PR 实测口径为 Atlas A3、GLM-5.1-w4a8、TP8/EP8、PD 8+8、bs=8、prompt=4096、output=512。 TPOT P90 为 63.15 ms → 60.75 ms（-3.80%），TPOT mean -3.69%，吞吐 +3.55%，单算子 kernel 0.1325 ms → 0.0970 ms（-26.8%）。这些数字来自 PR 实测，当前分支的验收仍需在我方 A3 同卡、同参数、同后端（`DSA_CPU_KV_BACKEND` 两臂一致）上做 A/B 复测。

## 2. 算子原始流程与 A3 优化位置

![fused_sparse_attention_overlap A3 数据流与优化位置](FSAO_A3_Optimization_Flow.svg)

原始算子先由 host 完成 tiling 和 workspace 布局，device 侧通过 `Process()` 启动选择更新与 PreloadPipeline。每个任务进入 `MergeKv` 后，命中项从 Selection Cache 读取，未命中项从 Full KV 读取，所有 token 被拼入 merge buffer，随后由 QKᵀ、softmax 和 AV 完成注意力计算。回写阶段再把 update token 写回 Selection Cache。

图中的橙色节点标出了 A3 优化挂载的位置。选择更新扩大 AIV 子核参与数，MergeKv 增加 32-token 窗口和离散搬运合并，UB 中的数据同时服务 merge GM 和 Selection Cache 两条写回路径，通用回写减少重复地址计算和无效读回，空闲核通过 helper 机制参与 MergeKv 搬运。

## 3. 文件与函数地图

| 优化点 | 文件 | 函数或区域 | 当前主线行号 | 代码定位关键字 |
|---|---|---|---:|---|
| ① 32-token 窗口 | `service_vector_mla.h` | `MergeKv` 窗口分支 | 3415-3566 | `winStart += 32`, `slotBuf` |
| ② helper 开关与分片 | `kernel_mla.h`、`service_vector_mla.h` | `InitCalcParamsEach`、`MergeKv` | 602-625, 3334-3361 | `numHelpers_`, `helperPartIdx_`, `partSize` |
| ② helper 握手与 workspace | `service_vector_mla.h`、`tiling.cpp` | credit/done、收尾、`GetWorkspaceSize` | 4251-4438, 398-403 | `SignalMergeDone`, `WaitHelperCredit`, `2 * actCoreNum * 64 * 8 * 4` |
| ③ UB 直写 | `service_vector_mla.h` | `FlushDirectSelectionUpdate`、回写 mask | 1371-1445, 2726-2731 | `directWrittenWindowMask_` |
| ④ 回写瘦身 Opt04 | `service_vector_mla.h` | `CopyOutSelectionUpdateFromKvMerge` | 2741-2750 | `base += 2` |
| ④ 回写瘦身 Opt02/03 | `service_vector_mla.h` | 同上 | 2751-2909 | `cachedPairTransposed`, `sparseWriteback` |
| ⑤ pair 双块与独立搬运 | `service_vector_mla.h` | `CanUsePairedSelectionCopy`, `CopyInSelectionKvPair`, `CopyInSingleKv`, `CopyInKv` | 1135-1310, 3478-3499 | `pairLo`, `blockCount = 2` |
| ⑥ 全 AIV 选择更新 | `service_vector_mla.h` | `RunAllCoreSelectionUpdate` | 2493-2503 | `workerCount = GetBlockNum() * 2` |

## 4. 六个优化点

### 4.1 优化① 32-token 窗口化（Phase A/B/C）

#### 原实现

原循环以 token pair 推进，每一对都携带 plan 解码、地址判断和 buffer 收尾。TopK 的外层 128 次 pair 迭代被组织成 8 次 32-token 窗口迭代，但窗口内部仍然扫描 token。

该窗口流程分为三个阶段。Phase A 负责把计划读进 `slotBuf`，Phase B 负责判断命中、miss 和 update 并安排搬运，Phase C 统一处理窗口收尾。这样可以减少每个 pair 都重复执行的收尾控制流，同时保持 token 的逻辑顺序。`winStart += 32` 把窗口级收尾从 pair 粒度提到 32-token 粒度，`slotBuf[32]` 让计划只在窗口开始阶段解码一次，回写路径的 `base += 2` 则让一次扫描消费 packed plan 的两个半字。这里削减的是重复判断、重复地址计算和重复同步带来的 scalar 控制开销，窗口内部仍然需要扫描 token。

#### 新实现

```cpp
// service_vector_mla.h:3415-3423
// 每次处理一个 32-token 窗口。
// mergeStopped 用于在非法地址时安全退出。
for (int32_t winStart = s2Start32; winStart < s2Limit32 && !mergeStopped; winStart += 32) {
    int32_t winCount = s2Limit32 - winStart;
    if (winCount > 32) winCount = 32;
    int32_t localBase = winStart - s2Start32;
```

```cpp
// service_vector_mla.h:3426-3438
// 一个 uint32 packed plan 同时承载两个 int16 计划值。
// 先落到 slotBuf，后续分类搬运只读 UB。
for (int32_t j = 0; j < winCount; j += 2) {
    uint32_t packedPlanValue =
        packedSelectionPlanLocal.GetValue((localBase + j) / 2);
    int32_t plan0 = static_cast<int16_t>(packedPlanValue & 0xFFFFU);
    int32_t plan1 = static_cast<int16_t>(packedPlanValue >> 16);
    slotBuf[j] = plan0;
    if (j + 1 < winCount) slotBuf[j + 1] = plan1;
}
```

```cpp
// service_vector_mla.h:3454-3476
// 当前 token 是命中项时，先判断后续 slot 是否连续。
// 连续命中直接合并成一个 run，一次搬运多个 token。
int32_t runLen = 1;
while (cur + runLen < winCount &&
       slotBuf[cur + runLen] == slotBuf[cur] + runLen) {
    runLen++;
}
if (selectionDirectRowStride_ <= 0 && selectionKvBlockSize_ > 0) {
    // 分页布局不能跨 Selection Cache block，先把 run 截断在当前 block 内。
    int32_t inBlock = static_cast<int32_t>(selectionKvBlockSize_ -
        (slotBuf[cur] - 1) % selectionKvBlockSize_);
    if (runLen > inBlock) runLen = inBlock;
}
if (runLen >= 2) {
    // 连续命中只生成一次搬运参数，减少逐 token 的地址计算和搬运调用。
    CopyInSelectionKvRun(
        mte2Size, mte3Size, mergeMte3Idx, selectionTokenOffset, runLen);
    cur += runLen;
    continue;
}
```

```cpp
// service_vector_mla.h:3478-3499
// 连续命中已经在前面扩展 run。
// 这里只处理孤立命中，并尝试按物理地址配对。
if (cur + 1 < winCount && slotBuf[cur + 1] > 0 &&
    slotBuf[cur + 1] != slotBuf[cur] + 1 && selectionPairedCopyActive_) {
    int64_t selectionTokenOffset2 = GetSelectionSlotTokenOffset(
        selectionDataRow_, slotBuf[cur + 1] - 1, cachedSelectionBlockTableIdx,
        cachedSelectionBlockNum);
    int64_t pairLo = selectionTokenOffset;
    int64_t pairHi = selectionTokenOffset2;
    if (pairHi < pairLo) {
        pairLo = selectionTokenOffset2;
        pairHi = selectionTokenOffset;
    }
    int64_t kvSrcStride = 0;
    int64_t ropeSrcStride = 0;
    if (CanUsePairedSelectionCopy(pairLo, pairHi, kvSrcStride, ropeSrcStride)) {
        CopyInSelectionKvPair(mte2Size, mte3Size, mergeMte3Idx,
            pairLo, kvSrcStride, ropeSrcStride);
        cur += 2;
        continue;
    }
}
```

```cpp
// service_vector_mla.h:3501-3517, 3540-3543
// pair 无法合并时，命中 token 退回单 token 搬运。
CopyInSingleKv(mte2Size, mte3Size, mergeMte3Idx, 0, -1,
               selectionTokenOffset, s2IdLimit, runInfo);
cur += 1;

// 普通 miss 先解析 Full KV 位置，再由 CopyInKv 负责搬入 UB。
GetRealS2Idx(tokenPos, s2IdxArray0, topkGmBaseOffset, runInfo);
CopyInKv(mte2Size, mte3Size, mergeMte3Idx, s2IdxArray0, s2IdxArray1,
         -1, -1, s2IdLimit, runInfo, ubTokenIdx0, ubTokenIdx1);
```

```cpp
// service_vector_mla.h:3557-3566
// 先把合并结果写入 merge GM，供后续 Cube 使用。
// 直写回写在同一窗口收尾，失败仍由通用回写兜底。
// Phase C: flush this window and its collected selection updates.
CopyOutMrgeResult(mte2Size, mte3Size, s2GmStartOffset, mergeMte3Idx, runInfo);
bool batchCollected = directCollectEnabled && useSelectionPlanSource;
FlushDirectSelectionUpdate(directUpdateDstSlot, directUpdateUbIdx,
    directUpdateCount, directCollectEnabled, mte3Size, mte2Size,
    mergeMte3Idx, directSelectionRow, batchCollected);
mte3Size = mte2Size;
SetFlag<AscendC::HardEvent::MTE3_MTE2>(mergeMte3Idx % 2);
mergeMte3Idx++;
needWaitMte3ToMte2 = true;
```

Phase A 把 32 个 packed plan 解到 `slotBuf[32]`。plan `>0` 是命中，真实 slot 为值减 1， `<0` 是 update，目标 slot 为负值减 1，`0` 是普通 miss。Phase B 优先扩连续 hit run， 再尝试 pair，miss 通过 `CopyInKv` 并收集直写信息。Phase C 调用 `CopyOutMrgeResult`，再调用 `FlushDirectSelectionUpdate`。

#### 为什么快

收益属于**scalar 控制流和窗口级收尾开销**。窗口内仍逐 token 扫描，不能写成 scalar 降为 1/16。省的是窗口级 flush、同步和 hit-run 中重复地址推导，窗口内的 `GetValue` 也复用已解码 的 `slotBuf`。

#### 生效条件与回退路径

快速窗口仅用于 `sparseBlockSize == 1` 且计划源可用的分支。尾窗、非窗口化 block size、计划 异常或 miss 地址非法时，保留的 pair 循环继续处理。

#### 代码定位

`winStart += 32`、`slotBuf`、`Phase C`。

### 4.2 优化② 空闲核 helper 搬运

#### 原实现

空闲 AIV 直接退出。新路径要求 `coreNum - usedCoreNum >= usedCoreNum`，只有空闲核足够为每个 活跃核提供一个 helper 时才开启。

helper 的职责是处理自己分片的 MergeKv 搬运。它从 Selection Cache 或 host Full KV 读取 token 到 UB，再把 UB 中的结果写入 target 共用的 `kvMergeGm_`。helper 不参与 Vec1、Vec2，也不直接推动 Cube 计算，因此注意力数学和主流水语义保持原样。同步上，target 先通过 `PublishHelperCredit` 发布写许可，helper 通过 `WaitHelperCredit` 取得许可后执行同一段 `MergeKv`，完成后在 `SignalMergeDone` 中执行 `pipe_barrier(PIPE_ALL)` 并原子累加 done，target 用 `WaitMergeDone` 等待回执，最后由 `FixValidSize` 合并双方有效长度。每轮开始前 `ZeroHelperSyncArea` 清空两条 ring，避免旧计数干扰新任务。

#### 新实现

```cpp
// kernel_mla.h:602-625
// 只有空闲核能一对一覆盖活跃核时才启用 helper。
// target/helper 通过 helperPartIdx_ 选择互补分片。
if (usedCoreNum < coreNum && coreNum - usedCoreNum >= usedCoreNum) {
    numHelpers_ = usedCoreNum;
}
if (aiCoreIdx >= usedCoreNum) {
    if constexpr (TEMPLATE_MODE == V_TEMPLATE) {
        uint32_t helperIdx = aiCoreIdx - usedCoreNum;
        if (helperIdx >= numHelpers_) {
            return;
        }
        isHelperAiCore_ = true;
        helperTargetAiCoreIdx_ = helperIdx;
        currCoreIdx = helperTargetAiCoreIdx_ / kvSplitNum;
        helperPartIdx_ = 1;
        helperPartCount_ = 2;
    } else {
        return;
    }
} else {
    currCoreIdx = aiCoreIdx / kvSplitNum;
    if (aiCoreIdx < numHelpers_) {
        helperPartIdx_ = 0;
        helperPartCount_ = 2;
    }
}
```

```cpp
// service_vector_mla.h:3334-3353
// alignUnit 以 pair 为最小切分单位。
// 不满足 helper 分片时保留原来的单段范围。
mergeSplitActive_ = helperPartCount_ > 1;
int64_t s2GmStartOffset;
int64_t s2GmLimit;
if (mergeSplitActive_) {
    int64_t alignUnit = 2L * constInfo.sparseBlockSize;
    int64_t subBlockSize = subBlockLimit - subBlockStart;
    if (subBlockSize < 0) {
        subBlockSize = 0;
    }
    int64_t partSize = CeilDiv(subBlockSize,
        (int64_t)helperPartCount_ * alignUnit) * alignUnit;
    s2GmStartOffset = subBlockStart + helperPartIdx_ * partSize;
    s2GmLimit = subBlockStart + (helperPartIdx_ + 1) * partSize;
    if (s2GmLimit > subBlockLimit) {
        s2GmLimit = subBlockLimit;
    }
    if (s2GmStartOffset > s2GmLimit) {
        s2GmStartOffset = s2GmLimit;
    }
} else {
    s2GmStartOffset = GetSubBlockIdx() == 0 ? 0 : CeilDiv(s2Pair, 2L) * 2 * constInfo.sparseBlockSize;
    s2GmLimit = GetSubBlockIdx() == 0 ? CeilDiv(s2Pair, 2L) * 2 * constInfo.sparseBlockSize : s2ProcessSize;
}
```

这里不是把数组切成两半交给两个核，而是**同一段 `MergeKv()`、不同的 `helperPartIdx_`，算出互补的 S2 区间**。`alignUnit` 保证 pair 不被拆开。256 token、两个 active pair 的示意是 V0-target `[0,64)`、V0-helper `[64,128)`、V1-target `[128,192)`、 V1-helper `[192,256)`。`InitHelperV0` 让 helper 的 `kvMergeGm_` 指向 target 的 merge 缓冲， 双方写不重叠区间，各自记录 valid size。

#### 握手协议与收尾

credit 是写许可，done 是完成回执，ring 是循环使用的信号槽数组。每个 pair 使用两条独立 ring，每条 64 槽，每槽 8 个 int32，即 32B，`slot = loop % 64`，`loop / 64` 区分圈次。 target 用 `PublishHelperCredit` 发布 `loop+1`，helper 用 `WaitHelperCredit` 轮询并以 `HELPER_POLL_BACKOFF=128` 退避。helper 先 `pipe_barrier(PIPE_ALL)`，再 `SignalMergeDone` 做 `SetAtomicAdd`。target 在 `WaitMergeDone` 中等待 `(loop / 64 + 1) * HELPER_SIGNALS_PER_BLOCK`，随后 `FixValidSize` 合并 target 与 helper 的有效 token 数，才通知 C1。

每轮启动前由 `ZeroHelperSyncArea` 清零 done/credit ring，`Process()` 中的同步保证清零可见， 避免上一轮残留计数让本轮提前放行。helper 只参与 MergeKv，不参与 Vec1、Vec2，也不直接通知 Cube。新增轮询、ring 下标、barrier 和计数合并 scalar，换取搬运并行度，收益集中在小 batch， yq 源仓库参考为 bs≤8 约 +27%~+33%。不满足一对一时 `numHelpers_ = 0`，走原路径。

```cpp
// kernel_mla.h:1012-1034
// helper 只负责等待许可、搬运和回执。
// target 等待完成后合并 valid size，再通知 Vec1/C1。
if (isHelperAiCore_) {
    vectorService.WaitHelperCredit(extraInfo0.loop);
    vectorService.MergeKv(extraInfo0);
    vectorService.SignalMergeDone(extraInfo0.loop);
    if (vectorService.IsSelectionUpdateEnabled()) {
        vectorService.CopyOutSelectionUpdateFromKvMerge(extraInfo0);
    }
} else {
    CrossCoreWaitFlag(3);
    if (helperPartCount_ > 1) {
        vectorService.PublishHelperCredit(extraInfo0.loop);
    }
    vectorService.MergeKv(extraInfo0);
    if (helperPartCount_ > 1) {
        vectorService.WaitMergeDone(extraInfo0.loop);
        vectorService.FixValidSize(extraInfo0);
    }
    CrossCoreSetFlag<ConstInfo::FUSED_SPARSE_ATTENTION_OVERLAP_SYNC_MODE2, PIPE_MTE3>(
        constInfo.syncV0C1);
    if (vectorService.IsSelectionUpdateEnabled()) {
        vectorService.CopyOutSelectionUpdateFromKvMerge(extraInfo0);
    }
}
```

```cpp
// service_vector_mla.h:4287-4337
// credit 表示 target 已释放一个 merge slot。
// helper 轮询 GM，并用退避降低轮询流量。
template <typename FusedSparseAttentionOverlapTraits>
__aicore__ inline void
FusedSparseAttentionOverlapVectorService<FusedSparseAttentionOverlapTraits>::PublishHelperCredit(uint32_t loop)
{
    if (GetSubBlockIdx() != 0) {
        return;
    }
    LocalTensor<int32_t> scratch = helperSyncBuff.Get<int32_t>()[(loop & 3) * HELPER_SYNC_SLOT_INT32];
    scratch.SetValue(0, static_cast<int32_t>(loop + 1));
    SetFlag<AscendC::HardEvent::S_MTE3>(HELPER_SYNC_EVENT_ID);
    WaitFlag<AscendC::HardEvent::S_MTE3>(HELPER_SYNC_EVENT_ID);
    DataCopyExtParams params;
    params.blockCount = 1;
    params.blockLen = HELPER_SYNC_SLOT_INT32 * sizeof(int32_t);
    params.srcStride = 0;
    params.dstStride = 0;
    DataCopyPad(mergeCreditGm_[mergeSyncPairOffset_ +
        (loop % HELPER_SYNC_RING) * HELPER_SYNC_SLOT_INT32], scratch, params);
}

template <typename FusedSparseAttentionOverlapTraits>
__aicore__ inline void
FusedSparseAttentionOverlapVectorService<FusedSparseAttentionOverlapTraits>::WaitHelperCredit(uint32_t loop)
{
    int32_t expected = static_cast<int32_t>(loop + 1);
    if (helperCreditSeen_ >= expected) {
        return;
    }
    LocalTensor<int32_t> scratch = helperSyncBuff.Get<int32_t>();
    DataCopyExtParams params;
    params.blockCount = 1;
    params.blockLen = HELPER_SYNC_SLOT_INT32 * sizeof(int32_t);
    params.srcStride = 0;
    params.dstStride = 0;
    DataCopyPadExtParams<int32_t> padParams{false, 0, 0, 0};
    uint32_t spinsink = 0;
    while (true) {
        DataCopyPad(scratch, mergeCreditGm_[mergeSyncPairOffset_ +
            (loop % HELPER_SYNC_RING) * HELPER_SYNC_SLOT_INT32], params, padParams);
        SetFlag<AscendC::HardEvent::MTE2_S>(HELPER_SYNC_EVENT_ID);
        WaitFlag<AscendC::HardEvent::MTE2_S>(HELPER_SYNC_EVENT_ID);
        helperCreditSeen_ = scratch.GetValue(0);
        if (helperCreditSeen_ >= expected) {
            break;
        }
        for (uint32_t i = 0; i < HELPER_POLL_BACKOFF; ++i) {
            spinsink = spinsink * 1664525 + 1013904223;
        }
    }
}
```

```cpp
// service_vector_mla.h:4339-4385
// barrier 确保 merge 数据先到 GM，再发布 done。
// target 按 ring 圈次等待足够的 helper 回执。
template <typename FusedSparseAttentionOverlapTraits>
__aicore__ inline void
FusedSparseAttentionOverlapVectorService<FusedSparseAttentionOverlapTraits>::SignalMergeDone(uint32_t loop)
{
    pipe_barrier(PIPE_ALL);
    LocalTensor<int32_t> scratch = helperSyncBuff.Get<int32_t>()[HELPER_SYNC_SLOT_INT32];
    scratch.SetValue(0, 1);
    SetFlag<AscendC::HardEvent::S_MTE3>(HELPER_SYNC_EVENT_ID);
    WaitFlag<AscendC::HardEvent::S_MTE3>(HELPER_SYNC_EVENT_ID);
    DataCopyParams params;
    params.blockCount = 1;
    params.blockLen = HELPER_SYNC_SLOT_INT32 * sizeof(int32_t) / 32;
    params.srcStride = 0;
    params.dstStride = 0;
    SetAtomicAdd<int32_t>();
    DataCopy(mergeDoneGm_[mergeSyncPairOffset_ +
        (loop % HELPER_SYNC_RING) * HELPER_SYNC_SLOT_INT32], scratch, params);
    SetAtomicNone();
}

template <typename FusedSparseAttentionOverlapTraits>
__aicore__ inline void
FusedSparseAttentionOverlapVectorService<FusedSparseAttentionOverlapTraits>::WaitMergeDone(uint32_t loop)
{
    uint32_t slot = loop % HELPER_SYNC_RING;
    int32_t expected = static_cast<int32_t>(
        (loop / HELPER_SYNC_RING + 1) * HELPER_SIGNALS_PER_BLOCK);
    LocalTensor<int32_t> scratch = helperSyncBuff.Get<int32_t>()[4 * HELPER_SYNC_SLOT_INT32];
    DataCopyExtParams params;
    params.blockCount = 1;
    params.blockLen = HELPER_SYNC_SLOT_INT32 * sizeof(int32_t);
    params.srcStride = 0;
    params.dstStride = 0;
    DataCopyPadExtParams<int32_t> padParams{false, 0, 0, 0};
    while (true) {
        DataCopyPad(scratch, mergeDoneGm_[mergeSyncPairOffset_ +
            slot * HELPER_SYNC_SLOT_INT32], params, padParams);
        SetFlag<AscendC::HardEvent::MTE2_S>(HELPER_SYNC_EVENT_ID);
        WaitFlag<AscendC::HardEvent::MTE2_S>(HELPER_SYNC_EVENT_ID);
        if (scratch.GetValue(0) >= expected) {
            break;
        }
    }
}
```

```cpp
// service_vector_mla.h:4389-4415
// target 与 helper 的有效 token 数在这里合并。
// 合并结果写回 validSize，供后续流水读取。
int32_t merged = v0ValidSizeUb_.GetValue(mergeSlot) + helperChunk.GetValue(mergeSlot);
writeChunk.SetValue(mergeSlot, merged);
DataCopyPad(kvValidSizeGm_[blockBase], writeChunk, fixParams);
```

```cpp
// service_vector_mla.h:4421-4438
// 每轮先构造全零槽。
// done 和 credit 两条 ring 一起清理，避免残留计数。
template <typename FusedSparseAttentionOverlapTraits>
__aicore__ inline void
FusedSparseAttentionOverlapVectorService<FusedSparseAttentionOverlapTraits>::ZeroHelperSyncArea()
{
    LocalTensor<int32_t> zeroLocal = helperSyncBuff.Get<int32_t>();
    Duplicate(zeroLocal, static_cast<int32_t>(0), HELPER_SYNC_RING * HELPER_SYNC_SLOT_INT32);
    DataCopyExtParams params;
    params.blockCount = 1;
    params.blockLen = HELPER_SYNC_RING * HELPER_SYNC_SLOT_INT32 * sizeof(int32_t);
    params.srcStride = 0;
    params.dstStride = 0;
    for (uint32_t pair = 0; pair < helperSyncPairs_; pair++) {
        uint32_t pairOffset = pair * HELPER_SYNC_RING * HELPER_SYNC_SLOT_INT32;
        DataCopyPad(mergeDoneGm_[pairOffset], zeroLocal, params);
        DataCopyPad(mergeCreditGm_[pairOffset], zeroLocal, params);
    }
}
```

```cpp
// tiling.cpp:398-403
// host 端为每个 active AIV 对预留两条 ring。
// 缺少这段空间会让同步区覆盖相邻 workspace。
// done/credit rings: 2 * active AIV cores * 64 slots * 8 int32.
workspaceSize_ += 2 * actCoreNum * 64 * 8 * 4;
```

#### 为什么快

这是**并行度优化**，代价是新增同步 scalar 和 GM 小事务。workspace 预留是内存契约，缺少 这段会让 ring 越界并覆盖相邻 workspace。

#### 生效条件与回退路径

必须满足空闲核数量对活跃核一对一覆盖。helper 参与时，`MergeKvFromSelection`、 `MergeKvFromSelectionWithSparseUpdates` 和直写收集都由 `!isHelperV0_` 守卫保护，helper 只搬运。 不满足门控时完全走单核原路径。

#### 代码定位

`numHelpers_`、`partSize`、`WaitHelperCredit`、`SignalMergeDone`、`FixValidSize`。

### 4.3 优化③ UB 直写 Selection Cache

#### 原实现

miss KV 原先先从 Full KV 进入 UB，再写 `kvMergeGm_`，回写阶段重新从 `kvMergeGm_` 读回 UB， 最后才写 Selection Cache，形成 Full KV → UB → merge GM → UB → Selection Cache 的重复路径。

#### 新实现

在 target 路径中，Full KV miss 进入 UB 后，第一路写 merge GM，保证 C1 可以继续消费连续 KV，第二路直接写 Selection Cache，避免为了回填再从 merge GM 读回一次。两路使用同一个 UB 来源下标，直写收集数组保存目标 slot 和 UB slot 的对应关系。代码上，Phase B 记录 `directUpdateUbIdx` 和 `directUpdateDstSlot`，Phase C 调用 `CopyOutMrgeResult` 完成 merge GM 写入，随后调用 `FlushDirectSelectionUpdate` 完成 Selection Cache 写入。

helper 只执行自己分片的第一路搬运。它通过 `InitHelperV0` 复用 target 的 `kvMergeGm_`，把从 Selection Cache 或 host Full KV 搬入 UB 的结果写入对应 S2 区间。由于 `directWritebackActive` 和特殊 Selection 快速路径都带有 `!isHelperV0_` 守卫，helper 不收集 `directUpdateUbIdx/directUpdateDstSlot`，也不执行 Selection Cache 的 UB 直写。Selection Cache 回写由 target 负责，helper 完成搬运后通过 done ring 通知 target。

```cpp
// service_vector_mla.h:3518-3535
// miss/update 取数时记录 UB 来源和 Selection 目标。
// 超过 32 条立即放弃直写，避免数组越界。
if (directCollectEnabled && directUpdateCount >= 0) {
    bool takeUpdate0 = slotBuf[cur] < 0 && ubTokenIdx0 >= 0;
    bool takeUpdate1 = slotBuf[cur + 1] < 0 && ubTokenIdx1 >= 0;
    if (directUpdateCount + (int64_t)takeUpdate0 + (int64_t)takeUpdate1 > 32) {
        directUpdateCount = -1;
    } else {
        if (takeUpdate0) {
            directUpdateUbIdx[directUpdateCount] = ubTokenIdx0;
            directUpdateDstSlot[directUpdateCount] = -slotBuf[cur] - 1;
            directUpdateCount++;
        }
        if (takeUpdate1) {
            directUpdateUbIdx[directUpdateCount] = ubTokenIdx1;
            directUpdateDstSlot[directUpdateCount] = -slotBuf[cur + 1] - 1;
            directUpdateCount++;
        }
    }
}
```

```cpp
// service_vector_mla.h:1378-1421
// 非完整窗口直接返回，交给 readback 路径。
// count==0 只有确认收集过本批次才设置 mask。
int64_t count = updateCount;
updateCount = 0;
collectEnabled = true;
if ((mte3Size & 31) != 0 || mte2Size - mte3Size != 32) {
    return;
}
int64_t windowIdx = mte3Size >> 5;
if (windowIdx >= 32) {
    return;
}
if (count <= 0) {
    if (count == 0 && batchCollected) {
        directWrittenWindowMask_ |= (1U << static_cast<uint32_t>(windowIdx));
    }
    return;
}
int64_t ubBase = mergeMte3Idx % 2 * 32 * 512;
int64_t ropeUbBase = mergeMte3Idx % 2 * 32 * 64;
DataCopyExtParams kvParams;
kvParams.blockLen = constInfo.headDim * sizeof(KV_T);
kvParams.srcStride = 0;
kvParams.dstStride = 0;
DataCopyExtParams ropeParams;
ropeParams.blockLen = constInfo.headDimRope * sizeof(KV_T);
ropeParams.srcStride = 0;
ropeParams.dstStride = 0;
```

```cpp
// service_vector_mla.h:1408-1444
// 连续的 UB slot 和目标 slot 合并为一个 run。
// 这里直接从 UB 写 Selection Cache，省去 merge GM 读回。
int64_t idx = 0;
while (idx < count) {
    int64_t destinationSlot = updateDstSlot[idx];
    int64_t destinationBlockTableIdx = destinationSlot / selectionKvBlockSize_;
    int64_t destinationBlockOffset = destinationSlot % selectionKvBlockSize_;
    int32_t destinationBlockNum = selectionKvBlockTableGm_.GetValue(
        selectionRow * selectionMaxBlockNum_ + destinationBlockTableIdx);
    int64_t srcStart = updateUbIdx[idx];
    int64_t runLen = 1;
    while (idx + runLen < count &&
           updateDstSlot[idx + runLen] == destinationSlot + runLen &&
           updateUbIdx[idx + runLen] == srcStart + runLen &&
           destinationBlockOffset + runLen < selectionKvBlockSize_) {
        runLen++;
    }
    if (destinationBlockNum >= 0) {
        kvParams.blockCount = runLen;
        int64_t dstKvAddr =
            (static_cast<int64_t>(destinationBlockNum) * selectionKvBlockSize_ +
             destinationBlockOffset) * static_cast<int64_t>(constInfo.headDim);
        DataCopyPad(selectionKvCacheGm_[dstKvAddr],
            kvMergUb_[ubBase + srcStart * static_cast<int64_t>(constInfo.headDim)], kvParams);
        if (constInfo.headDimRope > 0) {
            ropeParams.blockCount = runLen;
            int64_t dstRopeAddr =
                (static_cast<int64_t>(destinationBlockNum) * selectionKvBlockSize_ +
                 destinationBlockOffset) * static_cast<int64_t>(constInfo.headDimRope);
            DataCopyPad(selectionKRopeGm_[dstRopeAddr],
                ropeMergUb_[ropeUbBase + srcStart * static_cast<int64_t>(constInfo.headDimRope)],
                ropeParams);
        }
    }
    idx += runLen;
}
directWrittenWindowMask_ |= (1U << static_cast<uint32_t>(windowIdx));
```

```cpp
// service_vector_mla.h:2726-2731
// 回写函数仍然进入这里。
// mask 命中后只跳过当前窗口。
int64_t directWindowIdx = (localOffset - s2GmStartOffset) >> 5;
if (directWindowIdx < 32 &&
    ((directWrittenWindowMask_ >> static_cast<uint32_t>(directWindowIdx)) & 1U) != 0) {
    localOffset += writeCount;
    continue;
}
```

```cpp
// service_vector_mla.h:3557-3562
// merge 结果路径始终保留。
// 直写是否生效由 batchCollected 和窗口门控决定。
CopyOutMrgeResult(mte2Size, mte3Size, s2GmStartOffset, mergeMte3Idx, runInfo);
bool batchCollected = directCollectEnabled && useSelectionPlanSource;
FlushDirectSelectionUpdate(directUpdateDstSlot, directUpdateUbIdx,
    directUpdateCount, directCollectEnabled, mte3Size, mte2Size,
    mergeMte3Idx, directSelectionRow, batchCollected);
```

#### 为什么快

这是**搬运字节和控制流优化**。miss 数据仍要写 merge 缓冲供 C1 使用，但 Selection Cache 更新直接从 UB 写出，省掉 merge GM 的读回和回写前的地址重推导。

#### 生效条件与回退路径

必须同时满足窗口起点 32 对齐、窗口恰好 32 token、`useSelectionPlanSource`、 `sparseBlockSize == 1`、收集未溢出。收集超过 32 条会置 `-1` 放弃直写。`count == 0` 只有在 `batchCollected` 时才设置 mask。成功后 `directWrittenWindowMask_ |= (1U << windowIdx)`。

`CopyOutSelectionUpdateFromKvMerge()` 仍然会被调用。它在 2726-2731 检查 mask，已直写窗口 进入函数后 `continue`，这是函数内短路，不是取消调用。尾窗、溢出窗口和 `MergeKvFromSelection`、`MergeKvFromSelectionWithSparseUpdates` 等特殊快速路径仍由通用回写 兜底，这两个特殊路径带 `!isHelperV0_` 守卫。

#### 代码定位

`FlushDirectSelectionUpdate`、`directUpdateUbIdx`、`directWrittenWindowMask_`。

### 4.4 优化④ 回写兜底路径瘦身

三项都在 `CopyOutSelectionUpdateFromKvMerge`，mask 短路之后才执行。

#### Opt04 按 pair 解码

```cpp
// service_vector_mla.h:2741-2750
// 一次读取两个 packed plan 值。
// base += 2 让低半字和高半字成对处理。
int64_t cachedPairOffset = -1;
bool cachedPairTransposed = false;
for (int64_t base = 0; base < writeCount; base += 2) {
    int64_t basePlanIdx = localOffset - s2GmStartOffset + base;
    int64_t cachedPackedPlanIdx = basePlanIdx >> 1;
    uint32_t cachedPackedPlanValue = packedPlanLocal.GetValue(cachedPackedPlanIdx);
    int64_t pairCount = (base + 1 < writeCount) ? 2 : 1;
```

packed plan 原本就存在。本次改动是把逐 token 扫描改为 `base += 2`，复用一次 `GetValue`，省每 token 的除法、缓存比较和奇偶分支。这里不能写成“引入打包”或“计算量减半”。

#### Opt02 缓存 pair 转置关系

paired copy 可能因物理地址反序而交换 UB 内的两个逻辑 token。旧路径对每个 update 重推 `GetRealS2Idx`、`GetKeyGmOffset` 和 `CanUsePairedKvCopy`。新路径用 `cachedPairOffset/cachedPairTransposed` 在同一 pair 内复用关系，命中 Selection 的 pair 直接 跳过 Full KV 地址推导。省的是重复的 GM scalar 读和地址计算，不是 attention 数学。

```cpp
// service_vector_mla.h:2764-2808
// 同一个 pair 只计算一次物理转置关系。
// cachedPairTransposed 复用给 pair 内第二个 update。
if (constInfo.sparseBlockSize == 1 && pairOffset + 1 < s2ProcessSize) {
    bool pairTransposed;
    if (pairOffset == cachedPairOffset) {
        pairTransposed = cachedPairTransposed;
    } else {
        bool pairHasSelectionHit = false;
        int64_t pairPlanIdx = pairOffset - s2GmStartOffset;
        if (pairPlanIdx >= 0 && pairPlanIdx + 1 < planCount) {
            int64_t pairPackedPlanIdx = pairPlanIdx / 2;
            uint32_t pairPackedPlanValue =
                pairPackedPlanIdx == cachedPackedPlanIdx ? cachedPackedPlanValue :
                packedPlanLocal.GetValue(pairPackedPlanIdx);
            int16_t pairPlan0 = static_cast<int16_t>(pairPackedPlanValue & 0xFFFFU);
            int16_t pairPlan1 = static_cast<int16_t>(pairPackedPlanValue >> 16);
            pairHasSelectionHit = IsSelectionPlanHit(pairPlan0) ||
                IsSelectionPlanHit(pairPlan1);
        }
        pairTransposed = false;
        if (!pairHasSelectionHit) {
            int64_t realS2Idx0 = -1;
            int64_t realS2Idx1 = -1;
            GetRealS2Idx(pairOffset, realS2Idx0, runInfo.topKBaseOffset, runInfo);
            GetRealS2Idx(pairOffset + 1, realS2Idx1, runInfo.topKBaseOffset, runInfo);
            int64_t keyOffset0 = GetKeyGmOffset(realS2Idx0, runInfo, s2IdLimit);
            int64_t keyOffset1 = GetKeyGmOffset(realS2Idx1, runInfo, s2IdLimit);
            int64_t keySrcStride = 0;
            int64_t keyRopeSrcStride = 0;
            bool usedPairedCopy = keyOffset0 >= 0 && keyOffset1 >= 0 &&
                CanUsePairedKvCopy(realS2Idx0, realS2Idx1, keyOffset0, keyOffset1,
                    s2IdLimit, runInfo, keySrcStride, keyRopeSrcStride);
            pairTransposed = usedPairedCopy && keyOffset1 < keyOffset0;
        }
        cachedPairOffset = pairOffset;
        cachedPairTransposed = pairTransposed;
    }
}
```

#### Opt03 稀疏读回

```cpp
// service_vector_mla.h:2828-2864
// update 稀疏时按需读取，密集时走整窗分支。
// 这里增加 copy 次数换取更少的 GM 字节。
const bool sparseWriteback = (updateCount * 4 <= writeCount);
if (sparseWriteback) {
    kvParams.blockCount = 1;
    ropeParams.blockCount = 1;
    for (int64_t i = 0; i < updateCount; i++) {
        int64_t srcSlotIdx = updateSrcIdx[i];
        DataCopyPad(kvMergUb_[srcSlotIdx * static_cast<int64_t>(constInfo.headDim)],
            kvMergeGm_[runInfo.loop % MERGE_CACHE_GM_BUF_NUM * 512 * 576 +
                       (localOffset + srcSlotIdx) * static_cast<int64_t>(constInfo.headDim)],
            kvParams, padParams);
        if (constInfo.headDimRope > 0) {
            DataCopyPad(ropeMergUb_[srcSlotIdx * static_cast<int64_t>(constInfo.headDimRope)],
                kvMergeGm_[runInfo.loop % MERGE_CACHE_GM_BUF_NUM * 512 * 576 +
                           512 * static_cast<int64_t>(constInfo.headDim) +
                           (localOffset + srcSlotIdx) * static_cast<int64_t>(constInfo.headDimRope)],
                ropeParams, padParams);
        }
    }
} else {
    kvParams.blockCount = writeCount;
    DataCopyPad(kvMergUb_, kvMergeGm_[runInfo.loop % MERGE_CACHE_GM_BUF_NUM * 512 * 576 +
        localOffset * static_cast<int64_t>(constInfo.headDim)], kvParams, padParams);
    ropeParams.blockCount = writeCount;
    DataCopyPad(ropeMergUb_, kvMergeGm_[runInfo.loop % MERGE_CACHE_GM_BUF_NUM * 512 * 576 +
        512 * static_cast<int64_t>(constInfo.headDim) +
        localOffset * static_cast<int64_t>(constInfo.headDimRope)], ropeParams, padParams);
}
```

update 不超过四分之一时只读需要回写的 token。K=512、RoPE=64、2B，32 token/3 update 的 yq 源仓库参考账为 36,864B → 3,456B，约 -90.6%。代价必须同时说明，DataCopy 由 2 条升为 6 条，单条 blockLen 变短，这是“更多小拷贝换更少字节”。阈值不满足时继续整窗读回。

#### 为什么快

Opt04 省**scalar 控制流**，Opt02 省**GM scalar 读与地址计算**，Opt03 省**搬运字节数**， 但 Opt03 不省 DataCopy 条数。

#### 生效条件与回退路径

这三项只作用于未被直写 mask 跳过的通用回写。update 密度超过阈值、pair 不可复用或尾窗时， 保留的通用路径继续执行。

#### 代码定位

`base += 2`、`cachedPairTransposed`、`sparseWriteback`。

### 4.5 优化⑤ pair 地址排序与双块搬运

#### 原实现

旧的 `CanUsePairedSelectionCopy` 要求第二个物理 offset 大于第一个。物理地址反序时退回两次 单块搬运，K 和 RoPE 各自发两条 DataCopy。

#### 新实现

这里解决的是离散命中最容易浪费带宽的情况。TopK 中相邻的两个逻辑 token，物理 slot 可能前后颠倒。代码只交换当前 pair 的读取端点，让 stride 变成可用的正向距离，再把两个 block 一次搬入 UB。UB 中的逻辑位置由调用方继续维护，因此下游注意力看到的顺序不变。连续命中先走 `CopyInSelectionKvRun`，离散命中尝试 `CopyInSelectionKvPair`，pair 条件不满足时调用 `CopyInSingleKv`，普通 miss 则由 `CopyInKv` 计算 Full KV 地址后进入同一条单 token 回退路径。

```cpp
// service_vector_mla.h:1255-1268
// 只对当前两个命中 slot 做物理地址归一化。
// TopK 的逻辑顺序保持不变。
int64_t pairLo = selectionTokenOffset1;
int64_t pairHi = selectionTokenOffset2;
if (pairHi < pairLo) {
    pairLo = selectionTokenOffset2;
    pairHi = selectionTokenOffset1;
}
if (selectionPairedCopyActive_ && selectionHit1 && selectionHit2 &&
    CanUsePairedSelectionCopy(pairLo, pairHi, kvSrcStride, ropeSrcStride)) {
    CopyInSelectionKvPair(mte2Size, mte3Size, mergeMte3Idx,
                          pairLo, kvSrcStride, ropeSrcStride);
    return;
}
```

`CopyInSelectionKvPair`（1212-1231）把 `blockCount` 设为 2，并分别用 `kvSrcStride` 和 `ropeSrcStride` 发 K、RoPE 两条双块 DataCopy。窗口 Phase B 在 3478-3499 也使用同一逻辑。这里**只交换当前这一对的物理读取顺序，不是对 整个 TopK 排序**。连续 run 优先，pair 不成时退回单块 copy，所有分支都有回退。

```cpp
// service_vector_mla.h:1208-1231
// blockCount=2 让一次 DataCopy 搬两个 slot。
// K 与 RoPE 使用各自 stride，写入连续 UB 区域。
__aicore__ inline void CopyInSelectionKvPair(
    int64_t &mte2Size, int64_t mte3Size, int64_t mergeMte3Idx,
    int64_t selectionTokenOffset, int64_t kvSrcStride, int64_t ropeSrcStride)
{
    DataCopyExtParams copyParams;
    copyParams.blockCount = 2;
    copyParams.blockLen = constInfo.headDim * sizeof(KV_T);
    copyParams.srcStride = kvSrcStride;
    copyParams.dstStride = 0;
    DataCopyPadExtParams<KV_T> padParams;
    DataCopyPad(kvMergUb_[mergeMte3Idx % 2 * 32 * 512 +
        (mte2Size - mte3Size) * constInfo.headDim],
        selectionKvCacheGm_[selectionTokenOffset * constInfo.headDim],
        copyParams, padParams);
    copyParams.blockLen = constInfo.headDimRope * sizeof(KV_T);
    copyParams.srcStride = ropeSrcStride;
    DataCopyPad(ropeMergUb_[mergeMte3Idx % 2 * 32 * 64 +
        (mte2Size - mte3Size) * constInfo.headDimRope],
        selectionKRopeGm_[selectionTokenOffset * constInfo.headDimRope],
        copyParams, padParams);
    mte2Size += 2;
}
```

pair 条件不满足时，代码会回到 `CopyInSingleKv`，每次只搬一个逻辑 token。它同时覆盖 Selection Cache 命中和 Full KV miss，`selectionTokenOffset` 决定数据源，`mte2Size` 记录写入 UB 的位置。

```cpp
// service_vector_mla.h:1151-1183
__aicore__ inline void CopyInSingleKv(
    int64_t &mte2Size, int64_t mte3Size, int64_t mergeMte3Idx, int64_t realS2Idx,
    int64_t keyBNBOffset, int64_t selectionTokenOffset,
    int64_t s2IdLimit, const RunInfo &runInfo)
{
    // 两个来源都无效时，当前 token 不进入 merge 缓冲。
    if (selectionTokenOffset < 0 && keyBNBOffset < 0) {
        return;
    }
    // 尾部 token 可能不足一个 sparse block，先计算实际搬运长度。
    int64_t validS2Count =
        (realS2Idx + constInfo.sparseBlockSize > s2IdLimit ?
            s2IdLimit - realS2Idx : constInfo.sparseBlockSize);
    DataCopyExtParams intriParams;
    intriParams.blockLen = validS2Count * constInfo.headDim * sizeof(KV_T);
    intriParams.blockCount = 1;
    intriParams.dstStride = 0;
    intriParams.srcStride = 0;
    DataCopyPadExtParams<KV_T> padParams;
    // 命中项从 Selection Cache 读取，未命中项从 Full KV 读取。
    if (selectionTokenOffset >= 0) {
        DataCopyPad(kvMergUb_[mergeMte3Idx % 2 * 32 * 512 +
            (mte2Size - mte3Size) * constInfo.headDim],
            selectionKvCacheGm_[selectionTokenOffset * constInfo.headDim],
            intriParams, padParams);
    } else {
        DataCopyPad(kvMergUb_[mergeMte3Idx % 2 * 32 * 512 +
            (mte2Size - mte3Size) * constInfo.headDim],
            keyGm_[keyBNBOffset * constInfo.headDim], intriParams, padParams);
    }
    intriParams.blockLen = validS2Count * constInfo.headDimRope * sizeof(KV_T);
    if (selectionTokenOffset >= 0) {
        DataCopyPad(ropeMergUb_[mergeMte3Idx % 2 * 32 * 64 +
            (mte2Size - mte3Size) * constInfo.headDimRope],
            selectionKRopeGm_[selectionTokenOffset * constInfo.headDimRope],
            intriParams, padParams);
    } else {
        DataCopyPad(ropeMergUb_[mergeMte3Idx % 2 * 32 * 64 +
            (mte2Size - mte3Size) * constInfo.headDimRope],
            keyRopeGm_[keyBNBOffset * constInfo.headDimRope], intriParams, padParams);
    }
    mte2Size += validS2Count;
}
```

`CopyInKv` 先尝试连续 run 和 pair copy，失败后对两个 token 分别调用 `CopyInSingleKv`。当两个 token 都来自 Full KV 且 `CanUsePairedKvCopy` 不成立时，也会走同一条独立搬运回退路径，并记录各自的 UB 下标供直写或后续回写使用。

```cpp
// service_vector_mla.h:1272-1286
// pair copy 失败后，命中项保留 Selection slot，miss 项计算 Full KV 地址。
// 每个 token 都单独推进 mte2Size，并记录 miss 在 UB 中的槽位。
int64_t keyOffset1 = selectionHit1 ? -1 : GetKeyGmOffset(realS2Idx1, runInfo, s2IdLimit);
int64_t keyOffset2 = selectionHit2 ? -1 : GetKeyGmOffset(realS2Idx2, runInfo, s2IdLimit);
int64_t singleSlot1 = mte2Size - mte3Size;
CopyInSingleKv(mte2Size, mte3Size, mergeMte3Idx, realS2Idx1, keyOffset1,
               selectionHit1 ? selectionTokenOffset1 : -1, s2IdLimit, runInfo);
int64_t singleSlot2 = mte2Size - mte3Size;
CopyInSingleKv(mte2Size, mte3Size, mergeMte3Idx, realS2Idx2, keyOffset2,
               selectionHit2 ? selectionTokenOffset2 : -1, s2IdLimit, runInfo);
if (!selectionHit1 && keyOffset1 >= 0) {
    ubTokenIdx1 = singleSlot1;
}
if (!selectionHit2 && keyOffset2 >= 0) {
    ubTokenIdx2 = singleSlot2;
}
return;
```

```cpp
// service_vector_mla.h:1289-1310
// 两个 token 都是 Full KV 时，pair stride 不合法也逐个搬运。
// fallbackSlot 用来把实际写入位置传给后续 Selection Cache 回写。
if (unlikely(!usePairedCopy)) {
    int64_t fallbackSlot1 = mte2Size - mte3Size;
    CopyInSingleKv(mte2Size, mte3Size, mergeMte3Idx,
        realS2Idx1, keyOffset1, -1, s2IdLimit, runInfo);
    int64_t fallbackSlot2 = mte2Size - mte3Size;
    CopyInSingleKv(mte2Size, mte3Size, mergeMte3Idx,
        realS2Idx2, keyOffset2, -1, s2IdLimit, runInfo);
    if (keyOffset1 >= 0) {
        ubTokenIdx1 = fallbackSlot1;
    }
    if (keyOffset2 >= 0) {
        ubTokenIdx2 = fallbackSlot2;
    }
}
```

#### 为什么快

这是**DataCopy 条数优化**。满足 stride 时，K 和 RoPE 各由两条变一条。增加的只是当前 pair 的一次比较和可能的交换，UB 逻辑顺序仍靠 pair 转置信息保持。

#### 生效条件与回退路径

要求两个 token 都是有效 Selection hit、paired copy 开关开启、stride 合法且不溢出 int32。 连续命中先走 run，pair 失败走 `CopyInSingleKv`。

#### 代码定位

`pairLo`、`pairHi < pairLo`、`blockCount = 2`。

### 4.6 优化⑥ 全 AIV 子核参与选择更新（P0 修复）

#### 原实现

`workerIdx` 按 `(GetBlockIdx()/2)*2 + GetSubBlockIdx()` 覆盖两个 AIV 子核，但旧的 `workerCount` 只有 `GetBlockNum()`。第二个子核进入越界判断后直接 return，选择更新只使用一半 worker。

```cpp
// 优化前的 RunAllCoreSelectionUpdate
// 旧实现只按 block 数量计 worker。
// workerIdx 实际覆盖两个 AIV 子核。
uint32_t workerCount = GetBlockNum();
uint32_t workerIdx = (GetBlockIdx() / 2) * 2 + GetSubBlockIdx();
if (workerCount == 0 || workerIdx >= workerCount) {
    return;
}
```

#### 新实现

```cpp
// service_vector_mla.h:2499-2503
// 这里把两个 AIV 子核都纳入分工。
// 越界判断因此不会误伤第二个子核。
uint32_t workerCount = GetBlockNum() * 2;
uint32_t workerIdx = (GetBlockIdx() / 2) * 2 + GetSubBlockIdx();
if (workerCount == 0 || workerIdx >= workerCount) return;
```

#### 为什么快

这是**并行度修复**。单行 plan 处理逻辑没有改，静态分行从半数 AIV 扩展到全部 AIV，省掉 闲置子核带来的墙钟时间。

#### 生效条件与回退路径

只有 `UseSetResidentSelection()` 成立时才进入选择更新。其余场景在函数开头返回，原行为保持不变。

#### 代码定位

`RunAllCoreSelectionUpdate`、`workerCount = GetBlockNum() * 2`。

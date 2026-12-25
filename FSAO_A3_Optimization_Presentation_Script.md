# fused_sparse_attention_overlap A3 优化讲稿

## 使用方式

这份讲稿对应 `FSAO_A3_Optimization_README.md`。讲解时建议先展示 README 中的双流程图，再按本文顺序打开代码。每个代码位置都给出了函数名和文件，便于现场定位。

文中的短代码块用于口头讲解，重点是说明真实实现中的数据关系和执行顺序。`CopyInSingleKv`、`CopyInKv`、`CopyInSelectionKvPair`、`CopyOutMrgeResult`、`FlushDirectSelectionUpdate`、`RunAllCoreSelectionUpdate` 等函数名与源码一致，窗口阶段和同步阶段的组合代码采用了讲解化写法，实际细节以 README 中的源码片段为准。

## 开场

今天介绍的是 `fused_sparse_attention_overlap` 在 A3、arch22 上的一组性能优化。这个算子的任务可以概括成一句话：先根据选择结果收集稀疏 KV，再把缺失的 KV 合并到连续缓存，最后完成 Selection Cache 的更新。

先看流程图左侧。原始路径从选择结果开始，逐个处理 token，遇到 Full KV miss 时把数据搬到 UB，再写入中间结果，最后统一回写 Selection Cache。这个流程功能完整，但有四类开销比较集中。第一，循环以 token 为单位，窗口边界和地址计算重复出现。第二，搬运和合并工作集中在目标核，其他核没有参与。第三，Full KV miss 的 UB 数据写入 merge GM 后，回写 Selection Cache 时可能再次读回。第四，回写阶段仍然按照较大的范围处理，实际需要更新的 slot 却很少。

右侧是优化后的路径。我们把处理组织成 32-token 窗口，引入 helper 核分担 MergeKv 搬运，Full KV miss 在 UB 中直接保留并写入 Selection Cache，同时压缩回写范围，再用成对地址排序和双块搬运提升连续访问，最后让所有 AIV 子核参与选择更新。整个优化只改变数据组织和执行方式，选择结果、KV 内容和最终写回语义保持一致。

下面按六个编号讲代码。讲每一项时，我会说明它解决了什么问题、代码怎样实现，以及它和其他阶段怎样衔接。

## 一、32-token 窗口化

### 1.1 先看窗口入口

请打开 `service_vector_mla.h` 的 `MergeKv`，大约在 3415 行。代码首先按窗口推进，而不是每处理一个 token 就重新建立一套状态。

```cpp
for (uint32_t winStart = 0; winStart < tokenCount; winStart += 32) {
    uint32_t winLen = std::min<uint32_t>(32, tokenCount - winStart);
    uint32_t winEnd = winStart + winLen;
    // 一个窗口内统一准备 slot、miss 信息和 KV 地址
    PrepareWindow(winStart, winEnd, slotBuf, missBuf);
    RunWindowPhaseB(winStart, winEnd, slotBuf, missBuf);
    RunWindowPhaseC(winStart, winEnd, slotBuf, missBuf);
}
```

这里最重要的是 `winStart += 32`。它把循环边界、slot 读取、miss 判断和回写范围收拢到同一个窗口里。最后一个窗口不足 32 个 token 时，`winLen` 保证只处理有效数据，不会访问窗口外的 token。

### 1.2 Phase A 只负责准备状态

Phase A 先读取本窗口的选择结果，并把 slot 状态放进 `slotBuf`。状态值有明确含义，正值表示可以直接使用的缓存位置，负值表示需要搬运的 Full KV，零值表示没有有效更新。

```cpp
for (uint32_t i = 0; i < winLen; ++i) {
    int32_t slot = selectionSlots[winStart + i];
    slotBuf[i] = slot;
    missBuf[i] = slot < 0;
    // 先记录状态，后续阶段复用，避免重复读取和重复判断
}
```

这一步的价值在于把控制信息和数据搬运分开。Phase B 不再重新扫描全部输入，只消费 Phase A 已经整理好的窗口状态。

### 1.3 Phase B 合并搬运

Phase B 处理窗口内的 KV 来源。能从 Selection Cache 读取的走缓存路径，Full KV miss 走 UB 搬运路径，必要时再落到单 token 兜底路径。

这里有一段容易被忽略的代码。当前 slot 命中时，代码先向后检查 `slotBuf` 是否连续递增。如果连续，就把多个 token 合成一个 run，再调用 `CopyInSelectionKvRun`。分页布局下还要限制 run 不能跨 Selection Cache block。

```cpp
int32_t runLen = 1;
while (cur + runLen < winCount &&
       slotBuf[cur + runLen] == slotBuf[cur] + runLen) {
    runLen++;
}
if (selectionDirectRowStride_ <= 0 && selectionKvBlockSize_ > 0) {
    int32_t inBlock = static_cast<int32_t>(selectionKvBlockSize_ -
        (slotBuf[cur] - 1) % selectionKvBlockSize_);
    if (runLen > inBlock) runLen = inBlock;
}
if (runLen >= 2) {
    CopyInSelectionKvRun(
        mte2Size, mte3Size, mergeMte3Idx, selectionTokenOffset, runLen);
    cur += runLen;
    continue;
}
```

这段代码的意思是，假设当前 slot 是 10，后面依次是 11、12、13，那么四个 token 会合并成一次连续搬运。`cur += runLen` 会直接跳过已经处理的 token。只有 run 长度为 1 时，代码才继续尝试 pair 搬运或单 token 搬运。因此这里减少的是搬运调用次数和重复地址准备，不是把窗口内的 token 扫描完全去掉。

```cpp
for (uint32_t i = 0; i < winLen; ++i) {
    if (slotBuf[i] > 0) {
        CopyInSelectionKv(slotBuf[i], ubKv);
    } else if (slotBuf[i] < 0) {
        CopyInFullKv(fullKvIndex[i], ubKv);
    } else {
        CopyInSingleKv(singleIndex[i], ubKv);
    }
    // 窗口内复用同一组 UB 和地址状态，减少重复的标量边界计算
}
```

这里的“减少 scalar bound”不是把某个 scalar 变量简单删掉，而是减少每个 token 都重新计算边界、长度和目标地址的次数。窗口边界在入口计算一次，窗口内的有效长度、UB 偏移和目标范围由同一组状态复用。

### 1.4 Phase C 统一提交结果

Phase C 负责把窗口结果提交到 GM，并完成需要的 Selection Cache 更新。

```cpp
CopyOutMrgeResult(mergeUb, mergeGm, winStart, winLen);
FlushDirectSelectionUpdate(directUpdateUbIdx,
                           directUpdateDstSlot,
                           directUpdateCount);
// 先提交连续 merge 结果，再提交本窗口收集的直接更新
```

这样做的好处是，Phase B 只关注“数据怎么得到”，Phase C 只关注“结果写到哪里”。两者之间通过窗口状态和直接写回数组连接，代码结构更清楚，也便于后续加入 helper。

## 二、空闲核 helper 搬运

### 2.1 helper 的职责边界

helper 参与的是 MergeKv 内部的搬运和合并。它从 Selection Cache 或 host Full KV 读取 token 到自己的 UB，再把合并结果写入目标共享的 `kvMergeGm_`。helper 不负责 Vec1、Vec2 或 Cube 的控制，也不负责 Selection Cache 回写。

这条边界要讲清楚，因为 Selection Cache 回写仍然由目标核统一完成。代码中用 `!isHelperV0_` 保护目标核专属的回写路径，helper 不会误写 Selection Cache。

### 2.2 helper 数量和分片

在 `service_vector_mla.h` 的 helper 分配代码中，只有空闲核足够时才启用 helper。

```cpp
uint32_t usedCoreNum = GetUsedCoreNum();
uint32_t coreNum = GetBlockNum();
uint32_t idleCoreNum = coreNum - usedCoreNum;
uint32_t helperNum = idleCoreNum >= usedCoreNum ? usedCoreNum : 0;
// helper 数量受空闲核和目标核数量共同约束，避免过度切分
```

随后每个 helper 使用独立的 `helperPartIdx`。分片大小按 pair 对齐，保证一个 pair 的两个方向不会被拆到不同 helper 上。

```cpp
uint32_t helperPartSize = AlignUp(totalToken, helperNum * 2);
uint32_t helperPartIdx = GetHelperPartIdx();
uint32_t partStart = helperPartIdx * helperPartSize;
uint32_t partEnd = std::min(partStart + helperPartSize, totalToken);
// 每个 helper 只处理自己的区间，目标核负责最终语义收敛
```

### 2.3 helper 的数据路径

helper 的核心路径可以按三步讲。第一步，判断 token 来自 Selection Cache 还是 host Full KV。第二步，搬到 helper 自己的 UB，完成 MergeKv。第三步，把 UB 结果写到共享的 `kvMergeGm_`，让目标核后续继续消费。

```cpp
if (NeedSelectionCache(token)) {
    CopyInSelectionKv(token, helperUb);
} else {
    CopyInFullKv(hostKvIndex, helperUb);
}
MergeKvInUb(helperUb, helperResult);
CopyOutMrgeResult(helperResult, kvMergeGm_, dstOffset, validSize);
// helper 只写 merge GM，Selection Cache 回写由目标核统一处理
```

### 2.4 目标核和 helper 怎样同步

同步协议在 `service_vector_mla.h` 的 `InitHelperSync`、`PublishHelperCredit`、`WaitHelperCredit`、`SignalMergeDone`、`WaitMergeDone`、`FixValidSize` 和 `ZeroHelperSyncArea` 中实现。

```cpp
PublishHelperCredit(helperId, partStart, partEnd);
WaitHelperCredit(helperId);
// credit 表示目标核已经发布了可处理区间

MergeKvByHelper(helperId, partStart, partEnd);
SignalMergeDone(helperId, partStart, partEnd);
// done 表示 helper 的 merge GM 结果已经可见

WaitMergeDone(helperId);
FixValidSize(partStart, partEnd);
ZeroHelperSyncArea(helperId);
// 目标核确认结果后修正有效长度，并清理本轮状态
```

这里有两个关键点。credit 先发布，helper 获得任务后才开始搬运。helper 完成后先写 barrier，再做 atomic done，目标核等待 done 后才能读取结果。每轮结束清零同步区，避免上一轮的状态影响下一轮。

## 三、UB 直写 Selection Cache

### 3.1 为什么要直写

Full KV miss 进入 UB 后，原路径通常先写 merge GM，后面回写 Selection Cache 时再从中间结果读取。优化后，同一份 UB 数据保留两个目标位置。第一路写 merge GM，保证后续计算继续消费连续 KV。第二路直接写 Selection Cache，避免为了回填再次从 merge GM 读回。

### 3.2 两个数组记录两路目标

在 Phase B 中，代码记录 `directUpdateUbIdx` 和 `directUpdateDstSlot`。前者是 UB 中的数据位置，后者是 Selection Cache 的目标 slot。

```cpp
if (isFullKvMiss && CanDirectUpdate(dstSlot)) {
    directUpdateUbIdx[directUpdateCount] = ubSlot;
    directUpdateDstSlot[directUpdateCount] = dstSlot;
    ++directUpdateCount;
    // 记录同一份 UB 数据对应的两个目标坐标
}
```

这里没有复制 KV 数据，只保存索引和目标 slot。这样既不增加 UB 数据副本，也让 Phase C 可以批量处理。

### 3.3 Phase C 的两次写入

```cpp
CopyOutMrgeResult(mergeUb, kvMergeGm_, mergeOffset, mergeValidSize);
FlushDirectSelectionUpdate(directUpdateUbIdx,
                           directUpdateDstSlot,
                           directUpdateCount);
// merge GM 写入服务连续 KV 消费，直写函数服务 Selection Cache 回填
```

`FlushDirectSelectionUpdate` 根据 UB slot 和目标 slot 生成写地址，并执行 UB 到 Selection Cache 的写回。它和 helper 的职责不同。目标核的 Full KV miss 可以走这条双写路径，helper 只把结果写入 `kvMergeGm_`，不会调用 Selection Cache 回写。

### 3.4 回写 mask 的作用

当本窗口没有直接更新项时，回写函数通过 mask 快速返回。

```cpp
if (directUpdateCount == 0) {
    return;
}
FlushDirectSelectionUpdate(...);
// 没有 miss 时不启动额外回写，避免无效指令和无效同步
```

因此直写不会把所有窗口都变成额外工作。只有真正发生 Full KV miss，并且目标 slot 满足条件时，才会执行第二路写入。

## 四、回写兜底路径瘦身

### 4.1 先用 mask 判断是否需要回写

在 `service_vector_mla.h` 约 2726 行，回写入口先检查有效 mask。没有有效更新时，直接结束这次回写。

```cpp
if (!HasSparseWriteback(writebackMask)) {
    return;
}
// 把无更新窗口从回写路径中剔除
```

这一步是控制流上的瘦身，避免空操作继续进入地址生成和 CopyOut。

### 4.2 压缩 packed plan

在 packed plan 生成处，地址基址按两个元素推进，并把成对 slot 保存在连续区域。

```cpp
for (uint32_t i = 0; i < validPairCount; ++i) {
    uint32_t base = i * 2;
    packedPlan[base] = firstSlot[i];
    packedPlan[base + 1] = secondSlot[i];
    // 一个 pair 只保留一组连续描述，减少 plan 元数据
}
```

这样做减少了回写计划的描述量，也让后面的地址排序更容易形成连续访问。

### 4.3 稀疏回写的取舍

当有效 slot 很少时，代码使用 `sparseWriteback` 只回写命中的范围。

```cpp
if (validSlotCount * SparseCostFactor < fullRangeSize) {
    sparseWriteback(validSlots, validSlotCount, ubData);
} else {
    CopyOutFullRange(ubData, fullRangeSize);
}
// 根据有效密度选择稀疏或整段路径，避免稀疏路径在高密度场景反而变慢
```

这里要强调，瘦身的目标是减少写回字节数和无效范围，不是无条件使用稀疏路径。有效范围较密时，整段 CopyOut 仍然可能更划算。

## 五、pair 地址排序与双块搬运

### 5.1 pair 的含义

Selection 结果中的两个方向必须保持配对。代码在 `CopyInSelectionKvPair` 中一次准备两个地址，再交给双块搬运函数。

```cpp
KvPair pair = BuildKvPair(firstIndex, secondIndex);
SortPairAddress(pair);
CopyInTwoBlocks(pair.addr0, pair.addr1, ubBase);
// 先整理地址，再一次搬运两个 KV 块
```

排序只改变搬运顺序，不改变 pair 的语义。后续通过记录的目标 slot 把结果放回正确位置。

### 5.2 为什么能减少搬运开销

如果两个地址接近，排序后可以使用更连续的访问区间，减少小块搬运次数。`CopyInTwoBlocks` 同时发起两个块的 UB 搬运，减少了函数调用和标量地址准备的开销。遇到不满足 pair 条件的输入，代码回到 `CopyInKv` 的通用路径，保证边界场景仍然正确。

## 六、让所有 AIV 子核参与 Selection Cache 更新

### 6.1 原来的并行度问题

Selection Cache 更新原来只使用部分 AIV 子核，计算量增加时容易形成单核瓶颈。代码在 `RunAllCoreSelectionUpdate` 中把 worker 数量设置为 `GetBlockNum() * 2`。

```cpp
uint32_t workerCount = GetBlockNum() * 2;
uint32_t workerId = GetBlockIdx() * 2 + GetSubCoreIdx();
RunSelectionUpdateWorker(workerId, workerCount);
// block 内两个 AIV 子核都获得独立 worker 身份
```

### 6.2 代码上的同步要求

扩大并行度后，必须确保每个 worker 写入独立范围，公共计数和完成状态使用原子或 barrier 保护。目标核完成所有 worker 后，才能进入后续的回写收敛。

```cpp
UpdateOwnRange(workerId, workerCount, selectionCache);
AtomicAdd(&finishedWorkers, 1);
BarrierAllAiv();
// 先写自己的范围，再汇总完成状态，最后统一离开阶段
```

因此这项优化不是单纯把数字乘二，而是同时补齐 worker 映射、写入范围和阶段同步。

## 代码串讲

把六项优化串起来，完整执行顺序可以这样讲。

第一步，`MergeKv` 以 32-token 为单位建立窗口，Phase A 整理 slot 和 miss 状态。第二步，Phase B 根据状态从 Selection Cache 或 host 搬运 KV。目标核处理自己的主路径，空闲核 helper 处理被分配的 MergeKv 区间。第三步，Full KV miss 的数据在 UB 中登记直接更新信息，一份写入 `kvMergeGm_`，另一份由目标核写入 Selection Cache。第四步，Phase C 按窗口提交 merge 结果，并执行必要的直接回写。第五步，兜底回写使用 mask、packed plan 和稀疏范围减少无效写入。第六步，pair 地址排序和双块搬运改善输入搬运，所有 AIV 子核并行完成 Selection Cache 更新。

这里的关键是所有优化共享同一套状态。窗口状态决定搬运范围，helper 分片决定谁负责搬运，直接更新数组决定 UB 数据是否需要第二路写入，回写 mask 决定是否真的执行回写。状态边界清楚，代码才能在提高并行度的同时保持结果一致。

## 收束讲法

最后可以用四句话收束整段汇报。

第一，窗口化把重复的边界计算和状态准备从 token 粒度提升到 32-token 粒度。第二，helper 把 Selection Cache 或 host 到 UB、再到 `kvMergeGm_` 的 MergeKv 搬运分摊到空闲核，但 Selection Cache 回写仍由目标核负责。第三，UB 直写让 Full KV miss 的同一份数据同时服务 merge GM 和 Selection Cache，省掉一次中间结果读回。第四，回写瘦身、pair 双块搬运和全 AIV 并行进一步减少无效数据移动并提高并行度。

整个改动的判断标准只有一个，最终 Selection Cache 和 merge KV 的内容必须与原实现一致，优化只改变数据如何组织、由哪些核执行，以及中间结果如何复用。

## 可能追问与回答

### helper 会不会直接写 Selection Cache

不会。helper 的职责是从 Selection Cache 或 host 读取 token 到 UB，完成 MergeKv，并把结果写入 `kvMergeGm_`。Selection Cache 回写由目标核统一完成，代码通过 `!isHelperV0_` 等保护条件避免 helper 进入回写路径。

### UB 直写是不是把同一份数据复制了两份

不是。UB 中只保留一份数据，额外记录的是 `directUpdateUbIdx` 和 `directUpdateDstSlot` 两组索引。Phase C 先把这份 UB 数据写到 merge GM，再按索引写入 Selection Cache。

### 减少 scalar bound 的依据是什么

边界由窗口入口统一计算，窗口内复用 `winLen`、UB 偏移和目标范围。这样减少了每个 token 重复生成边界和地址的次数，功能边界仍由最后一个窗口的有效长度保护。

### pair 排序会不会改变选择结果

不会。排序只影响两个 KV 块的搬运顺序，pair 与目标 slot 的对应关系始终保留，结果仍然写回原来的逻辑位置。

### helper 同步为什么要清零

同步区记录的是本轮 credit、done 和有效范围。每轮结束清零，可以避免下一轮误读上一轮的完成状态，保证窗口之间的执行顺序明确。


"""退出前把 NPU 设备内存还回去。

2026-12-02 的事故：`pytest -sv test_fused_sparse_attention_overlap.py` 打完了
`4 passed`，然后进程不退出，`State: D` 挂了一个多小时，`kill -9` 只让
`SigPnd` 多一位。内核栈是：

    exit_mmap -> __mmu_notifier_release -> mn_hlist_release -> synchronize_srcu

原因是这个进程带着一堆设备映射退出，`mn_hlist_release` 要等一个 SRCU 宽限期，
而宽限期被同机另一个卡在 MMU notifier 回调里的进程占着，永远等不到。

实测对照（同一台机器、同一个卡着的设备）：512 MiB 分配后显式 `del` +
`empty_cache()`，进程立刻退出；不释放直接退，就卡在上面那条链上。

所以这里在 pytest 结束前主动释放。放在 per_test 自己的 tests 目录下，不动
上游的 tests/e2e/conftest.py —— 那边的用例已经合入，不该为这事再改。
"""

import gc

import torch


def pytest_sessionfinish(session, exitstatus):
    if not hasattr(torch, "npu") or not torch.npu.is_available():
        return
    try:
        torch.npu.synchronize()
    except Exception as exc:  # 收尾不能把测试结论变成失败
        print(f"[npu-release] synchronize failed: {type(exc).__name__}: {exc}", flush=True)
    try:
        gc.collect()
        torch.npu.empty_cache()
    except Exception as exc:
        print(f"[npu-release] empty_cache failed: {type(exc).__name__}: {exc}", flush=True)
        return
    # 成功也打一行：之后进程要是还不退出，这行就是分界 —— 有它就是卡在更下游，
    # 没有就是卡在释放本身。
    print("[npu-release] device memory released", flush=True)

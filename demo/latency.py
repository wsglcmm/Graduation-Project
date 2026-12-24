"""目標位置更新 → GoalPoint 送出的延遲（STP TC-S01、效能測試計畫 PT-01）。

量的是：C 拿到新的目標觀測，到「包含這次觀測（或更新的觀測）的 GoalPoint」寫進 WebSocket 為止。
- 時間一律用 time.monotonic()（C 這台機器的時鐘），單位 s；不能和 PX4 / Gazebo 的時間相減。
- 某一步因為 send_hz 限速沒有送出時，那次更新會留到下一次送出才結算，所以等待時間也算在內。
- 不包含：影像偵測（B 離線處理）、GoalPoint 往返（連線統計的 ack_rtt_ms）、A 收到後的執行時間。

四個時間點（同一次更新）：
    update  開始處理新的目標觀測
    fused   融合與卡爾曼濾波完成
    planned 目標點算好（含 Agent 決策輪詢與去衝突；LLM 在背景執行，不會卡在這裡）
    sent    GoalPoint 寫進 WebSocket
"""
from __future__ import annotations

import csv
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, List, Optional

FIELDS = ["t_s", "update_s", "fused_s", "planned_s", "sent_s", "fuse_ms", "plan_ms", "send_ms", "total_ms"]


@dataclass
class Update:
    t_s: float  # Demo 引擎時間，方便和 actions.csv 對照
    update: float
    fused: float
    planned: float
    sent: Optional[float] = None

    @property
    def total_ms(self) -> float:
        return (self.sent - self.update) * 1000

    def row(self) -> list:
        return [f"{self.t_s:.1f}"] + [f"{x:.6f}" for x in (self.update, self.fused, self.planned, self.sent)] + [
            f"{x * 1000:.3f}" for x in (self.fused - self.update, self.planned - self.fused, self.sent - self.planned,
                                        self.sent - self.update)]


def percentile(values: List[float], q: float) -> Optional[float]:
    """線性內插的百分位數（q = 0–100）；沒有資料時回 None。"""
    if not values:
        return None
    s = sorted(values)
    k = (len(s) - 1) * q / 100
    lo = int(k)
    hi = min(lo + 1, len(s) - 1)
    return s[lo] + (s[hi] - s[lo]) * (k - lo)


class GoalLatency:
    """update() 由引擎每步呼叫；take_batch() 由機隊後端在真的要送出時呼叫。"""

    def __init__(self) -> None:
        self._pending: List[Update] = []
        self._done: List[Update] = []
        self._lock = threading.Lock()  # sent 由連線的背景執行緒回報
        self._taken = 0  # 已交給連線送出的更新數；和 _done 的差 = 送出失敗或還在路上
        self.dropped = 0  # 更新後沒有目標點可送（例如還沒有計畫），不列入延遲

    def add(self, t_s: float, update: float, fused: float, planned: float) -> None:
        self._pending.append(Update(t_s, update, fused, planned))

    def take_batch(self) -> Callable[[float], None]:
        """取走目前累積的更新，回傳「送出完成」時要呼叫的函式（參數為 time.monotonic()）。"""
        batch, self._pending = self._pending, []
        self._taken += len(batch)

        def sent(at: float) -> None:
            with self._lock:
                for u in batch:
                    u.sent = at
                self._done.extend(batch)
        return sent

    def records(self) -> List[Update]:
        with self._lock:
            return list(self._done)

    def summary(self) -> Optional[dict]:
        """沒有接 A 的 SITL（替身不經過 WebSocket）時回 None。"""
        recs = self.records()
        if not recs:
            return None
        total = [r.total_ms for r in recs]
        part = {"fuse": [(r.fused - r.update) * 1000 for r in recs],
                "plan": [(r.planned - r.fused) * 1000 for r in recs],
                "send": [(r.sent - r.planned) * 1000 for r in recs]}
        out = {"n": len(recs), "not_sent": self.dropped + len(self._pending) + self._taken - len(recs),
               "p50_ms": percentile(total, 50), "p95_ms": percentile(total, 95), "max_ms": max(total)}
        for k, v in part.items():
            out[f"{k}_p50_ms"], out[f"{k}_p95_ms"] = percentile(v, 50), percentile(v, 95)
        return {k: round(v, 3) if isinstance(v, float) else v for k, v in out.items()}

    def write(self, path: Path) -> None:
        with open(path, "w", encoding="utf-8-sig", newline="") as f:
            w = csv.writer(f)
            w.writerow(FIELDS)
            w.writerows(r.row() for r in self.records())


now = time.monotonic

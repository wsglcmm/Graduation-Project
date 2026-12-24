"""目標位置更新 → GoalPoint 送出的延遲紀錄（STP TC-S01）。"""
import csv
import time

import pytest

from demo.latency import FIELDS, GoalLatency, percentile


def test_percentile_known_values():
    assert percentile([], 95) is None
    assert percentile([7.0], 95) == 7.0
    assert percentile([4.0, 1.0, 3.0, 2.0], 50) == pytest.approx(2.5)
    assert percentile(list(range(101)), 95) == pytest.approx(95.0)


def test_skipped_step_waits_for_next_send():
    """第 1 步被限速沒送出，要等第 2 步一起結算：等待時間算在內。"""
    lat = GoalLatency()
    lat.add(0.1, update=10.000, fused=10.001, planned=10.003)
    lat.add(0.2, update=10.100, fused=10.101, planned=10.103)
    lat.take_batch()(10.105)
    assert [r.total_ms for r in lat.records()] == pytest.approx([105.0, 5.0])
    s = lat.summary()
    assert s["n"] == 2 and s["max_ms"] == pytest.approx(105.0) and s["not_sent"] == 0
    assert s["fuse_p50_ms"] == pytest.approx(1.0) and s["plan_p50_ms"] == pytest.approx(2.0)


def test_failed_or_unsent_updates_are_reported():
    lat = GoalLatency()
    lat.add(0.1, 1.0, 1.0, 1.0)
    lat.take_batch()(1.01)
    lat.add(0.2, 1.1, 1.1, 1.1)
    lat.take_batch()  # 送出失敗：沒有回報
    lat.add(0.3, 1.2, 1.2, 1.2)  # 還沒送
    lat.dropped += 1  # 沒有計畫
    assert lat.summary()["n"] == 1 and lat.summary()["not_sent"] == 3


def test_summary_is_none_without_sitl():
    assert GoalLatency().summary() is None


def test_csv(tmp_path):
    lat = GoalLatency()
    lat.add(1.5, 1.0, 1.001, 1.003)
    lat.take_batch()(1.004)
    lat.write(tmp_path / "x.csv")
    rows = list(csv.DictReader(open(tmp_path / "x.csv", encoding="utf-8-sig")))
    assert list(rows[0]) == FIELDS and float(rows[0]["total_ms"]) == pytest.approx(4.0) and rows[0]["t_s"] == "1.5"


def test_engine_records_latency_over_websocket():
    pytest.importorskip("websockets")
    from coord_transform.config import load_camera_config, load_error_model
    from demo.engine import DemoEngine
    from demo.run import ROOT
    from fleet_link import FleetLink, SitlFleet
    from fleet_link.fake_server import FakeAServer, FakeConfig
    from llm_agent.commander import Commander
    from sim2d import RabbitConfig

    ids = ["uav1", "uav2", "uav3"]
    with FakeAServer(FakeConfig(climb_mps=30.0), port=0) as srv, FleetLink(srv.uri, heartbeat_s=0.5) as link:
        fleet = SitlFleet(link)
        fleet.ensure_airborne(ids)
        eng = DemoEngine(load_camera_config(ROOT / "config" / "camera.yaml"),
                         load_error_model(ROOT / "config" / "error_model.yaml"),
                         Commander(ids, llm=None, period_s=1.0), rabbit=RabbitConfig(start_ne=(0.0, 0.0), seed=0), fleet=fleet)
        for _ in range(25):
            eng.step()
            time.sleep(eng.dt)
        s = eng.summary()["goal_latency"]
    assert s["n"] >= 15
    assert all(r.update <= r.fused <= r.planned <= r.sent for r in eng.latency.records())
    assert s["p50_ms"] < 200  # 寬鬆上限，只防止時鐘或單位弄錯

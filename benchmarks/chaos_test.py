#!/usr/bin/env python3
"""B4: chaos tests against the RUNNING stack (`make demo SITES="site_b site_c site_traffic"`).

Infrastructure faults (data loss measured end-to-end, node hash-chain seq vs seqs stored at the fog):
  kill+restart mosquitto | fog ingest | influxdb   (docker kill = SIGKILL, OUTAGE_S seconds down)
Attacks / faults (expected rejection or detection):
  corrupt one MQTT message | delete a record in the chain | replay an old message |
  disconnect the video source (node must alert and recover)
Out: results/chaos_tests.csv
"""
from __future__ import annotations

import csv
import json
import shutil
import sqlite3
import subprocess
import sys
import time

from influxdb_client import InfluxDBClient

from common.config import ROOT, load_config, resolve
from common.mqtt import connect, make_client, topic
from tier1_node.signer import MetricsSigner

OUTAGE_S = 20
SITES = ["site_b", "site_c", "site_traffic"]
cfg = load_config()
IC = cfg["influxdb"]
Q = InfluxDBClient(url=IC["url"], token=IC["token"], org=IC["org"]).query_api()


def chain_db(site):
    return resolve(cfg["node"]["data_dir"]) / site / "chain.db"


def max_seq(site):
    with sqlite3.connect(chain_db(site)) as c:
        return c.execute("SELECT COALESCE(MAX(seq),0) FROM chain").fetchone()[0]


def backlog(site):
    with sqlite3.connect(chain_db(site)) as c:
        return c.execute("SELECT COUNT(*) FROM chain WHERE published=0").fetchone()[0]


def fog_seqs(site, lo, hi):
    flux = f'''from(bucket:"{IC['bucket']}") |> range(start:-2h)
      |> filter(fn:(r)=> r._measurement=="integrity" and r._field=="seq" and r.site_id=="{site}" and r.kind=="metrics")
      |> filter(fn:(r)=> r._value > {lo} and r._value <= {hi}) |> keep(columns:["_value"])'''
    return {int(r.get_value()) for t in Q.query(flux) for r in t.records}


def integrity_count(reason, since):
    flux = f'''from(bucket:"{IC['bucket']}") |> range(start: {int(since)})
      |> filter(fn:(r)=> r._measurement=="integrity" and r._field=="count" and r.reason=="{reason}")
      |> group() |> sum()'''
    return int(sum(r.get_value() for t in Q.query(flux) for r in t.records))


def alerts_since(site, kind, since):
    flux = f'''from(bucket:"{IC['bucket']}") |> range(start: {int(since)})
      |> filter(fn:(r)=> r._measurement=="alerts" and r._field=="count" and r.site_id=="{site}" and r.type=="{kind}")
      |> group() |> sum()'''
    return int(sum(r.get_value() for t in Q.query(flux) for r in t.records))


def wait_drained(timeout=180):
    end = time.time() + timeout
    while time.time() < end:
        if all(backlog(s) == 0 for s in SITES):
            return True
        time.sleep(2)
    return False


def admin_client(identity="admin"):
    """MQTT session. Attacks publish as the device whose credentials an attacker would have to steal
    (the ACL lets a device write only its own topics), so the fog's crypto checks are what is tested."""
    c = make_client(f"chaos-{identity}-{time.time_ns()}", identity=identity)
    connect(c)
    c.loop_start()
    for _ in range(100):
        if c.is_connected():
            break
        time.sleep(0.1)
    return c


_CLIENTS = {}


def pub(c, t, payload: bytes):
    site = t.split("/")[1]
    if site not in _CLIENTS:
        _CLIENTS[site] = admin_client(site)
    _CLIENTS[site].publish(t, payload, qos=1).wait_for_publish(5)


def infra(name, container):
    lo = {s: max_seq(s) for s in SITES}
    t0 = time.time()
    subprocess.run(["docker", "kill", container], capture_output=True)
    time.sleep(OUTAGE_S / 2)
    peak = max(backlog(s) for s in SITES)
    time.sleep(OUTAGE_S / 2)
    peak = max(peak, max(backlog(s) for s in SITES))
    subprocess.run(["docker", "start", container], capture_output=True)
    drained = wait_drained()
    time.sleep(15)  # fog -> influx flush
    hi = {s: max_seq(s) for s in SITES}
    produced = sum(hi[s] - lo[s] for s in SITES)
    received = sum(len(fog_seqs(s, lo[s], hi[s])) for s in SITES)
    return {"test": name, "expected": "no data loss: node store-and-forward / broker persistent session / fog write buffer",
            "actual": f"produced={produced} received={received} peak_node_backlog={peak} drained={drained} "
                      f"recovery_s={time.time() - t0 - OUTAGE_S:.0f}",
            "records_produced": produced, "records_lost": produced - received,
            "pass": produced > 0 and produced == received}


def corrupt(c):
    since = time.time()
    with sqlite3.connect(chain_db("site_b")) as db:
        body, h, sig = db.execute("SELECT body, record_hash, signature FROM chain WHERE published=1 "
                                  "ORDER BY seq DESC LIMIT 1").fetchone()
    rec = {**json.loads(body), "hash": h, "signature": sig}
    rec["ots"] += 100  # inflate the audience
    pub(c, topic("site_b", "metrics"), json.dumps(rec).encode())
    pub(c, topic("site_b", "metrics"), b'{"v":1,"site_id":"site_b",\x00garbage')
    time.sleep(4)
    n_hash, n_json = integrity_count("hash_mismatch", since), integrity_count("bad_json", since)
    return {"test": "corrupt one MQTT message (inflated ots + garbage bytes)",
            "expected": "both rejected (hash_mismatch, bad_json); nothing written as data",
            "actual": f"hash_mismatch={n_hash} bad_json={n_json}", "records_produced": 2, "records_lost": "",
            "pass": n_hash >= 1 and n_json >= 1}


def replay(c):
    since = time.time()
    with sqlite3.connect(chain_db("site_c")) as db:
        body, h, sig = db.execute("SELECT body, record_hash, signature FROM chain WHERE published=1 "
                                  "ORDER BY seq DESC LIMIT 1 OFFSET 5").fetchone()
    pub(c, topic("site_c", "metrics"), json.dumps({**json.loads(body), "hash": h, "signature": sig}).encode())
    time.sleep(4)
    n = integrity_count("replay", since)
    return {"test": "replay an old (validly signed) message", "expected": "rejected: replay (seq not increasing)",
            "actual": f"replay rejections={n}", "records_produced": 1, "records_lost": "", "pass": n >= 1}


def delete_record(c):
    since = time.time()
    subprocess.run([sys.executable, "-m", "scripts.provision", "--sites", "site_chaos"], cwd=ROOT,
                   capture_output=True)
    tmp = ROOT / "data" / "chaos"  # chain persists across runs so seq keeps increasing
    s = MetricsSigner(ROOT / "keys" / "nodes" / "site_chaos.key", tmp / "chain.db", "site_chaos")
    base = {"v": 1, "window_s": 5.0, "ots": 1, "impressions": 0, "attention_rate": 0.0, "avg_dwell_s": 0.0,
            "vehicle_count": 0, "creative_breakdown": {}}
    recs = [s.sign_record({**base, "ts": time.time() + i * 0.01}) for i in range(3)]
    for r in (recs[0], recs[2]):  # recs[1] deleted in transit / from the log
        pub(c, topic("site_chaos", "metrics"), json.dumps(r).encode())
        time.sleep(1)
    time.sleep(3)
    n = integrity_count("chain_break", since)
    return {"test": "delete a record from the hash chain", "expected": "gap detected (chain_break) on next record",
            "actual": f"chain_break flags={n}", "records_produced": 3, "records_lost": "1 (deliberately)",
            "pass": n >= 1}


def disconnect_video():
    since = time.time()
    src = ROOT / "data" / "chaos" / "camera.mp4"
    src.unlink(missing_ok=True)
    p = subprocess.Popen([sys.executable, "-m", "tier1_node.run", "--site", "site_b", "--headless", "--source",
                          str(src), "--max-seconds", "45"], cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                         text=True)
    time.sleep(15)
    alerted = alerts_since("site_b", "camera_disconnected", since)
    shutil.copy(ROOT / "data" / "videos" / "street_b.mp4", src)  # camera comes back
    out, _ = p.communicate(timeout=120)
    frames = int(out.rsplit("frames=", 1)[1].split()[0]) if "frames=" in out else 0
    return {"test": "disconnect video source (camera unplugged, then restored)",
            "expected": "camera_disconnected alert within seconds; node keeps running and resumes when source returns",
            "actual": f"alerts={alerted} frames_after_restore={frames} exit={p.returncode}",
            "records_produced": "", "records_lost": "", "pass": alerted >= 1 and frames > 0 and p.returncode == 0}


def main():
    only = sys.argv[1:]  # optional substrings: run a subset and merge into the existing CSV
    if only:
        out = ROOT / "results" / "chaos_tests.csv"
        old = list(csv.DictReader(open(out))) if out.exists() else []
        rows = []
        for name, ctr in [("kill+restart MQTT broker (mosquitto)", "edgesight-mosquitto"),
                          ("kill+restart fog ingest subscriber", "edgesight-fog"),
                          ("kill+restart InfluxDB", "edgesight-influxdb")]:
            if any(o in name for o in only):
                rows.append(infra(name, ctr))
        c = admin_client()
        for fn, key in ((corrupt, "corrupt"), (replay, "replay"), (delete_record, "delete")):
            if key in only:
                rows.append(fn(c))
        new = {r["test"]: r for r in rows}
        merged = [new.pop(r["test"], r) for r in old] + list(new.values())
        with open(out, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(merged[0]))
            w.writeheader()
            w.writerows(merged)
        for r in rows:
            print(r)
        return
    rows = []
    for name, ctr in [("kill+restart MQTT broker (mosquitto)", "edgesight-mosquitto"),
                      ("kill+restart fog ingest subscriber", "edgesight-fog"),
                      ("kill+restart InfluxDB", "edgesight-influxdb")]:
        r = infra(name, ctr)
        print(r, flush=True)
        rows.append(r)
        time.sleep(10)
    c = admin_client()
    for fn in (corrupt, replay, delete_record):
        r = fn(c)
        print(r, flush=True)
        rows.append(r)
    c.loop_stop()
    # the site_b node is stopped during this test so two processes don't share its chain
    subprocess.run(["pkill", "-f", "tier1_node.run --site site_b"])
    time.sleep(3)
    r = disconnect_video()
    print(r, flush=True)
    rows.append(r)
    with open(ROOT / "results" / "chaos_tests.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"{sum(r['pass'] for r in rows)}/{len(rows)} passed")


if __name__ == "__main__":
    main()

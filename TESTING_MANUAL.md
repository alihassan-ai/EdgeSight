# EdgeSight — Manual Live Test Guide

Run these tests **in order** on the demo laptop (macOS, webcam = billboard camera, screen = billboard).
Fill in **Actual** and **Pass/Fail** as you go. Unless stated otherwise, commands run from the repo root in a
terminal where the venv is active: `source .venv/bin/activate`.

**Timing rules of thumb.** Nodes publish one signed record every **5 s**, Grafana refreshes every **5 s**,
so a change in front of the camera should appear on the dashboard in **≤ 15 s**. Ad slots are **10 s**.

**Grafana.** http://localhost:3000 → user `admin`, password = `GF_ADMIN_PASSWORD` in `.env`
(`grep GF_ADMIN_PASSWORD .env`). The dashboard "EdgeSight — Edge AI Billboard Analytics" opens by default.
Use the **Billboard** drop-down (top left) to filter sites; time range "Last 30 minutes".

**Exact counts.** The fog adds differential-privacy noise (ε = 1 by default), so single counts jitter by ±1–2.
For tests T02–T07 switch noise off first (`python -m scripts.set_epsilon inf`); T13 turns it back on.

---

## T01 — Startup

| Field | Value |
|---|---|
| Purpose | One command starts the fog/cloud stack, three replay billboards and the Tier-0 sensor simulator; the live webcam billboard starts in the foreground. |
| Preconditions | Docker Desktop running; ≥ 5 GB free disk; videos downloaded (`bash scripts/get_videos.sh` once); no other EdgeSight running (`make stop`). |
| Steps | 1. `make demo SITES="site_b site_c site_traffic"` · 2. In a **second terminal**: `source .venv/bin/activate && python -m tier1_node.run --site site_a` (allow camera access if macOS asks, then re-run) · 3. `bash scripts/smoke_test.sh` · 4. Open Grafana and log in. |
| Expected | Step 1 ends with "EdgeSight running"; step 2 opens two windows: **EdgeSight Billboard** (an ad with a QR code bottom-right) and **EdgeSight Debug (faces blurred)** (webcam, FPS + model version in the top-left). Step 3 prints `smoke: 12 passed, 0 failed`. In Grafana, **Active billboards** shows **4** within 30 s, and the **Billboard nodes** table lists site_a, site_b, site_c, site_traffic with state `active`. |
| Actual | |
| Pass/Fail | |

## T02 — Live people counting (OTS)

| Field | Value |
|---|---|
| Purpose | The webcam node detects and counts people on-device. |
| Preconditions | T01 passed. `python -m scripts.set_epsilon inf` (Privacy budget stat shows **inf** within 10 s). Billboard filter = **site_a**. Nobody in view for 15 s first. |
| Steps | 1. Walk into the camera view, stand still ~2 m away facing **sideways** (not looking at the screen) for 5 s. 2. Walk out of view. 3. Ask a second person to walk in and out. |
| Expected | Debug window draws a **red** box labelled `P<n>` around each person. **People passing by (OTS)** for site_a increases by **1 per person** (total +2) within 15 s; the "People passing per minute" chart shows a site_a bump. No count increase while the room is empty. |
| Actual | |
| Pass/Fail | |

## T03 — Looking vs not looking (impressions)

| Field | Value |
|---|---|
| Purpose | Head-pose attention: only people who look at the screen ≥ 1 s count as impressions. |
| Preconditions | T02 done, ε = inf, filter = site_a. |
| Steps | 1. Stand 1–1.5 m from the laptop, **face turned ≥ 45° away** from the screen for 5 s. 2. Then **look straight at the screen** for 3 s. 3. Step out. |
| Expected | Step 1: box stays **red**, no `LOOK` label, impressions unchanged. Step 2: box turns **green** with `LOOK` and the seconds counter rises; **Impressions (looked ≥ 1 s)** increases by **exactly 1** within 15 s; **Attention rate** rises. (The face in the debug window is blurred.) |
| Actual | |
| Pass/Fail | |

## T04 — Dwell time

| Field | Value |
|---|---|
| Purpose | Average look time is measured. |
| Preconditions | ε = inf, filter = site_a, time range "Last 5 minutes" (so earlier visits don't dominate). |
| Steps | Walk in, **look at the screen continuously for ~6 s** (watch the seconds counter in the debug label), walk out. |
| Expected | Debug label reaches ≈ `6.0s`. **Average look time** shows a value in the **4–8 s** range within 15 s (mean of impressed viewers in the range). |
| Actual | |
| Pass/Fail | |

## T05 — Per-creative attribution

| Field | Value |
|---|---|
| Purpose | Impressions are credited to the ad that was on screen. |
| Preconditions | ε = inf, filter = site_a. Note the current bar values in **Impressions by creative**. |
| Steps | 1. Watch the billboard window; when the **coffee** ad appears (the debug overlay also shows the current creative name), walk in and look at the screen for 2 s, then leave. 2. Repeat for a different ad (e.g. **food**). |
| Expected | **Impressions by creative**: the `coffee` bar +1 after step 1 and the `food` bar +1 after step 2 (each within 15 s); other bars unchanged. The **QR funnel** table "looked" column changes the same way. |
| Actual | |
| Pass/Fail | |

## T06 — Bandit adaptation

| Field | Value |
|---|---|
| Purpose | Thompson sampling learns which creative earns attention and shows it more often. |
| Preconditions | ε = inf, filter = site_a. Panel **Bandit belief** visible. |
| Steps | For ~3 minutes: **look at the screen only while the `phone` ad is showing**, look away (or leave) for all other ads. Count how often `phone` appears in the last 6 slots vs the first 6. |
| Expected | In **Bandit belief**, the `phone` line rises above the other three (others drift down as they collect non-rewards). `phone` is selected noticeably more often in the later slots than the 1-in-4 rate of round-robin. Simulation reference: +58 % ± 2 % impressions vs round-robin (`results/bandit_sim.csv`). |
| Actual | |
| Pass/Fail | |

## T07 — Vehicle exposure

| Field | Value |
|---|---|
| Purpose | Vehicles are detected on the traffic camera and their ground speed/exposure estimated via homography. |
| Preconditions | site_traffic running (T01). Filter = **site_traffic**, time range "Last 15 minutes". |
| Steps | Look at the **Vehicles** row for 2 minutes. |
| Expected | **Vehicles per minute** > 0 every few minutes (the parking-lot clip loops every 30 s); **Average vehicle speed** shows values around **8–15 km/h** (calibrated parking-lot speeds, `results/traffic_calibration.csv`); **Driver exposure time** grows. |
| Actual | |
| Pass/Fail | |

## T08 — Uplink loss: store-and-forward

| Field | Value |
|---|---|
| Purpose | Nodes keep working offline and deliver every record after the link returns (no data loss). |
| Preconditions | All sites running, filter = All. Note **Records verified**. (On a single laptop, turning Wi-Fi off does not cut `localhost`, so the uplink loss is simulated by stopping the broker.) |
| Steps | 1. `docker stop edgesight-mosquitto` · 2. Wait **60 s** (the webcam node keeps counting; walk past it once) · 3. Optionally turn Wi-Fi off/on now to show the edge keeps working without internet · 4. `docker start edgesight-mosquitto` · 5. Wait 60 s. |
| Expected | During the outage the **Billboard nodes** table freezes and the **unsent records** column (backlog) grows (≈ 1 per 5 s per site) after the broker returns, then drops to **0** within ~30 s. No gap appears in the **People passing per minute** chart for the outage minute once data is backfilled; your walk-past in step 2 is counted. `Messages rejected` does not increase. Reference: `results/chaos_tests.csv` (0 records lost). |
| Actual | |
| Pass/Fail | |

## T09 — Tamper detection

| Field | Value |
|---|---|
| Purpose | Inflated, garbage, replayed or deleted records are detected at the fog. |
| Preconditions | Stack running. Note **Messages rejected**. |
| Steps | 1. `python -m benchmarks.chaos_test corrupt replay delete` (≈ 20 s). |
| Expected | Terminal prints three dicts with `'pass': True`. Within 15 s, **Messages rejected** increases by **≥ 3** and **Rejections by reason** lists `hash_mismatch` (site_b), `bad_json` (site_b), `replay` (site_c); `site_chaos` shows a `chain_break` flag (deleted record). The real site_b/site_c data keep flowing (Data verified stays ≥ 99 %). |
| Actual | |
| Pass/Fail | |

## T10 — OTA model update (good and tampered)

| Field | Value |
|---|---|
| Purpose | Signed over-the-air detector updates are hot-swapped without restart; tampered models are rejected. |
| Preconditions | All 4 nodes running. Panels **OTA model updates** and **Model version per site** visible. |
| Steps | 1. `python -m tier2_fog.ota_publish --variant fp32_320 --version demo1` · 2. Wait 10 s · 3. `python -m tier2_fog.ota_publish --variant int8_320 --version evil1 --tamper` · 4. `python -m tier2_fog.ota_publish --variant int8_320 --version evil2 --unsigned` |
| Expected | Step 1: every node terminal/log prints `OTA applied fp32_320@demo1`; the webcam debug overlay switches to `fp32_320@demo1` **without the window closing**; OTA table shows 4 green `applied` rows; **Model version per site** changes colour within 10 s. Step 3: 4 red `rejected` rows, reason **sha256_mismatch**; nodes keep `fp32_320@demo1`. Step 4: `rejected`, reason **unsigned**. |
| Actual | |
| Pass/Fail | |

## T11 — Health alert: camera blocked

| Field | Value |
|---|---|
| Purpose | Edge self-monitoring raises alerts to the fog. |
| Preconditions | site_a running. Panel **Health alerts**. |
| Steps | Cover the webcam with your hand/a sticky note for 5 s, then uncover. |
| Expected | site_a terminal prints `ALERT camera_blocked: brightness=…` within **2 s**; **Health alerts** table shows a `camera_blocked` row for site_a within 10 s. Repeated covering within 30 s does not spam new rows (cooldown). |
| Actual | |
| Pass/Fail | |

## T12 — Duty cycling: sleep and wake

| Field | Value |
|---|---|
| Purpose | Tier-0 PIR sensor puts the node to sleep when nobody is around and wakes it on motion. |
| Preconditions | site_a running. Panel **Node state (awake / asleep)**. |
| Steps | 1. In a third terminal: `python -m tier0_esp32.sim_sensor --site site_a --pattern never` · 2. Wait **35 s** · 3. Ctrl-C, then `python -m tier0_esp32.sim_sensor --site site_a --pattern always` · 4. Wait 10 s, Ctrl-C. (Optional: run the Wokwi ESP32 in `tier0_esp32/` instead and click the PIR.) |
| Expected | Step 2: after ~30 s without motion the billboard window **dims** with "power save (no motion)", the debug window stops updating, the site_a row in **Node state** turns **asleep** (blue). Step 3: within **2 s** the billboard is bright again and site_a is **awake**. **Tier-0 sensor** chart shows motion 0 → 1. The **energy saved** column for site_a becomes > 0 %. Reference: `results/energy.csv` (quiet site: 55 % asleep → −32 % estimated energy). |
| Actual | |
| Pass/Fail | |

## T13 — Differential-privacy ε change

| Field | Value |
|---|---|
| Purpose | Privacy budget is applied at the fog and visible/adjustable at runtime. |
| Preconditions | Stack running. |
| Steps | 1. `python -m scripts.set_epsilon 0.1` · 2. Watch **Impressions per minute** for 1 minute · 3. `python -m scripts.set_epsilon 1.0` |
| Expected | **Privacy budget ε (active)** shows **0.1** within 10 s; per-minute charts become visibly noisy (values jump by ±10s, can go negative — noise is unbiased). After step 3 the stat shows **1** and the noise shrinks (±1–2). Reference: `results/dp_tradeoff.csv`. |
| Actual | |
| Pass/Fail | |

## T14 — QR scan with a phone

| Field | Value |
|---|---|
| Purpose | Per-creative QR attribution closes the funnel exposed → looked → scanned. |
| Preconditions | Phone on the **same Wi-Fi** as the laptop. macOS firewall allows incoming connections for Docker (System Settings → Network → Firewall). Note the **QR funnel** table. |
| Steps | 1. Point the phone camera at the QR code on the billboard window while e.g. the `sneaker` ad is showing. 2. Open the link. |
| Expected | Phone opens `http://<laptop-LAN-IP>:8000/q/site_a/sneaker` and shows "Thanks for scanning! Your Sneaker offer is on its way." The **QR funnel** `scanned` value for `sneaker` (and the "scans (all)" table) increases by 1 within 10 s. |
| Actual | |
| Pass/Fail | |

## T15 — Multi-site view

| Field | Value |
|---|---|
| Purpose | One fog/cloud serves several billboards. |
| Preconditions | 4 sites running. |
| Steps | 1. Billboard filter = **All**. 2. Select only **site_b**. 3. Select **site_a + site_traffic**. |
| Expected | Step 1: per-minute charts show one line per site (site_a, site_b, site_c, site_traffic), node table lists 4 rows. Step 2: all panels show only site_b data. Step 3: only those two. **Suggested slot prices** table lists 24 slots per selected site, sorted by rank. |
| Actual | |
| Pass/Fail | |

## T16 — Shutdown

| Field | Value |
|---|---|
| Purpose | Clean stop; data persists for the next run. |
| Preconditions | — |
| Steps | 1. Press **Esc** in the billboard window (or Ctrl-C in the site_a terminal). 2. `make stop` 3. `make status` 4. `docker ps` |
| Expected | site_a prints `stopped. frames=… published=… backlog=0`. `make stop` prints `stopped site_b`, `site_c`, `site_traffic`, the sensor, then removes the containers. `make status` shows no running node; `docker ps` shows no `edgesight-*` containers. Next `make demo` shows the earlier data again (volumes kept). |
| Actual | |
| Pass/Fail | |

---

### Troubleshooting
* No webcam window / "camera_disconnected" alerts: grant Terminal camera access (System Settings → Privacy & Security → Camera) and restart the site_a command.
* Grafana "No data": check the time range and the Billboard filter; run `bash scripts/smoke_test.sh`.
* Node cannot connect: `docker logs edgesight-mosquitto | tail`; credentials come from `.env` (`make provision` regenerates missing ones).
* Disk full → Docker hangs: keep ≥ 5 GB free; `docker builder prune -f`.

#!/usr/bin/env python3
"""Change the fog's differential-privacy epsilon at runtime: python -m scripts.set_epsilon 0.5|inf"""
import json
import sys
import time

from common.config import load_config
from common.mqtt import connect, make_client, topic

cfg = load_config()
eps = sys.argv[1] if len(sys.argv) > 1 else "1.0"
c = make_client(f"admin-eps-{int(time.time())}", identity="admin", cfg=cfg)
connect(c, cfg)
c.loop_start()
for _ in range(50):
    if c.is_connected():
        break
    time.sleep(0.1)
c.publish(topic("fog", "control", cfg=cfg), json.dumps({"dp_epsilon": eps}), qos=1).wait_for_publish(5)
c.loop_stop()
print(f"epsilon -> {eps}")

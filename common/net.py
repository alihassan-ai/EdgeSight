"""Network helpers."""
import socket


def lan_ip() -> str:
    """Best-effort LAN IP of this machine (no packets are sent: UDP connect only sets the route)."""
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(("10.255.255.255", 1))
        return s.getsockname()[0]
    except OSError:
        return "127.0.0.1"
    finally:
        s.close()

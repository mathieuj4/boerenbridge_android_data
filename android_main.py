"""Entry point used by the Android app: starts the game server inside the app and returns its port.
The server listens on the Wi-Fi network too, so friends on the same Wi-Fi can join from their own phones."""
import os
import threading

_port = None


def start(data_dir, ips=""):
    global _port
    if _port is not None:
        return _port
    os.environ["BB_DATA"] = data_dir
    os.environ["BB_LOGS"] = os.path.join(os.path.dirname(data_dir), "bb_logs")      # your recorded games; survive app updates of the assets
    import play
    play.EXTRA_IPS.extend([x for x in (ips or "").split(",") if x])
    srv = play.make_server("0.0.0.0", 8000)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    _port = srv.server_address[1]
    return _port

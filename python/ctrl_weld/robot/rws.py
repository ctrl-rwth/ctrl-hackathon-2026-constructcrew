"""Read-only ABB Robot Web Services (RWS 2.0, OmniCore) client: joints, tool0 pose,
operating mode.

    python -m ctrl_weld.robot.rws            # joints [deg], tool0 [mm, q], mode

Only GET requests: this module cannot move the robot. Defaults come from
``configs/robot/<name>.yaml`` (``real.rws_ip``, ``real.rws_port``): OmniCore serves
RWS 2.0 over HTTPS (self-signed certificate) with Basic auth, default user
``Default User`` / ``robotics``. A cookie jar keeps one RWS session, because the
controller limits the number of sessions.

Units: joints in deg (as on the FlexPendant), positions in mm, quaternion
q1..q4 = w x y z; ``tool0`` in ``wobj0`` / base coordinates.
"""

from __future__ import annotations

import argparse
import base64
import http.cookiejar
import json
import ssl
import sys
import time
import urllib.error
import urllib.request
from collections.abc import Sequence
from dataclasses import dataclass

ACCEPT = "application/hal+json;v=2.0"
DEFAULT_USER = "Default User"
DEFAULT_PASSWORD = "robotics"


class RwsError(RuntimeError):
    pass


def parse_jointtarget(doc: dict) -> list[float]:
    """``/rw/motionsystem/mechunits/<unit>/jointtarget`` -> [j1..j6] deg."""
    try:
        state = doc["state"][0]
        return [float(state[f"rax_{i}"]) for i in range(1, 7)]
    except (KeyError, IndexError, TypeError, ValueError) as exc:
        raise RwsError(f"unexpected jointtarget response: {doc!r:.300}") from exc


def parse_robtarget(doc: dict) -> list[float]:
    """``.../robtarget`` -> [x, y, z (mm), q1, q2, q3, q4]."""
    try:
        s = doc["state"][0]
        return [float(s[k]) for k in ("x", "y", "z", "q1", "q2", "q3", "q4")]
    except (KeyError, IndexError, TypeError, ValueError) as exc:
        raise RwsError(f"unexpected robtarget response: {doc!r:.300}") from exc


OPMODES = {
    "AUTO": "auto",
    "MANR": "manual reduced speed",
    "MANF": "manual full speed",
    "INIT": "init",
}


def parse_panel_value(doc: dict, key: str) -> str:
    """``/rw/panel/{opmode,speedratio,ctrl-state}`` -> the ``key`` value."""
    try:
        return str(doc["state"][0][key])
    except (KeyError, IndexError, TypeError) as exc:
        raise RwsError(f"unexpected panel response: {doc!r:.300}") from exc


@dataclass
class Panel:
    opmode: str  # AUTO | MANR | MANF | INIT ...
    speedratio: int  # speed override [%]
    ctrlstate: str  # motoron | motoroff | guardstop | emergencystop ...

    def describe(self) -> str:
        mode = OPMODES.get(self.opmode, self.opmode)
        return f"mode {mode}, speed override {self.speedratio}%, {self.ctrlstate}"


@dataclass
class RobotState:
    joints_deg: list[float]
    tool0: list[float]  # x y z [mm] q1..q4, tool0 in base (wobj0)

    def pose_line(self) -> str:
        """The capture prompt format: ``p x y z q1 q2 q3 q4; j j1 .. j6``."""
        p = " ".join(f"{v:.6f}" for v in self.tool0)
        j = " ".join(f"{v:.6f}" for v in self.joints_deg)
        return f"p {p}; j {j}"


class RwsClient:
    def __init__(
        self,
        host: str = "192.168.125.1",
        port: int = 443,
        user: str = DEFAULT_USER,
        password: str = DEFAULT_PASSWORD,
        mechunit: str = "ROB_1",
        timeout: float = 3.0,
    ) -> None:
        self.base = f"https://{host}:{port}"
        self.mechunit = mechunit
        self.timeout = timeout
        ctx = ssl.create_default_context()
        ctx.check_hostname = False
        ctx.verify_mode = ssl.CERT_NONE  # controller uses a self-signed certificate
        self.opener = urllib.request.build_opener(
            urllib.request.HTTPSHandler(context=ctx),
            urllib.request.HTTPCookieProcessor(http.cookiejar.CookieJar()),
        )
        token = base64.b64encode(f"{user}:{password}".encode()).decode()
        self.headers = {"Accept": ACCEPT, "Authorization": f"Basic {token}"}

    @classmethod
    def from_robot_config(cls, robot: str = "gofa_crb15000_12_127", **kw) -> RwsClient:
        from ctrl_weld.hardware import load_robot_config

        cfg = load_robot_config(robot)
        return cls(cfg.real.rws_ip, cfg.real.rws_port, **kw)

    def get(self, path: str) -> dict:
        req = urllib.request.Request(
            self.base + path, headers=self.headers, method="GET"
        )
        try:
            with self.opener.open(req, timeout=self.timeout) as resp:
                return json.loads(resp.read().decode())
        except urllib.error.HTTPError as exc:
            raise RwsError(f"GET {path}: HTTP {exc.code} {exc.reason}") from exc
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            raise RwsError(f"GET {path}: cannot reach {self.base} ({exc})") from exc

    def joints_deg(self) -> list[float]:
        return parse_jointtarget(
            self.get(f"/rw/motionsystem/mechunits/{self.mechunit}/jointtarget")
        )

    def tool0(self) -> list[float]:
        return parse_robtarget(
            self.get(
                f"/rw/motionsystem/mechunits/{self.mechunit}/robtarget"
                "?tool=tool0&wobj=wobj0&coordinate=Base"
            )
        )

    def panel(self) -> Panel:
        """Operating mode, speed override and motor state (read-only)."""
        return Panel(
            parse_panel_value(self.get("/rw/panel/opmode"), "opmode"),
            int(parse_panel_value(self.get("/rw/panel/speedratio"), "speedratio")),
            parse_panel_value(self.get("/rw/panel/ctrl-state"), "ctrlstate"),
        )

    def state(self) -> RobotState:
        return RobotState(self.joints_deg(), self.tool0())

    def stationary_state(
        self, tol_deg: float = 0.01, wait_s: float = 0.2, tries: int = 10
    ) -> RobotState:
        """Joints + tool0, only once two reads ``wait_s`` apart agree within ``tol_deg``."""
        prev = self.joints_deg()
        for _ in range(tries):
            time.sleep(wait_s)
            st = self.state()
            if (
                max(abs(a - b) for a, b in zip(prev, st.joints_deg, strict=True))
                <= tol_deg
            ):
                again = self.joints_deg()
                if (
                    max(abs(a - b) for a, b in zip(again, st.joints_deg, strict=True))
                    <= tol_deg
                ):
                    return st
            prev = st.joints_deg
        raise RwsError("robot is still moving; wait until it stops")


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        prog="python -m ctrl_weld.robot.rws",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument(
        "--robot", default="gofa_crb15000_12_127", help="configs/robot (RWS address)"
    )
    p.add_argument("--host", default="", help="override real.rws_ip")
    p.add_argument(
        "--watch", type=float, default=0.0, help="repeat every N s (0 = once)"
    )
    ns = p.parse_args(argv)
    client = RwsClient.from_robot_config(ns.robot)
    if ns.host:
        client = RwsClient(ns.host)
    while True:
        try:
            st = client.state()
        except RwsError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 1
        j = "  ".join(f"{v:9.3f}" for v in st.joints_deg)
        t = st.tool0
        print(f"joints [deg]: {j}")
        print(
            f"tool0 [mm]:   x {t[0]:.2f}  y {t[1]:.2f}  z {t[2]:.2f}   "
            f"q [{t[3]:.5f}, {t[4]:.5f}, {t[5]:.5f}, {t[6]:.5f}]"
        )
        try:
            print(f"controller:   {client.panel().describe()}")
        except RwsError as exc:
            print(f"controller:   unknown ({exc})")
        if ns.watch <= 0:
            return 0
        time.sleep(ns.watch)


if __name__ == "__main__":
    sys.exit(main())

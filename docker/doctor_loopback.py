"""ROS 2 pub/sub loopback check used by ``make doctor`` (no simulation needed)."""

from __future__ import annotations

import sys
import time

import rclpy
from rclpy.node import Node
from std_msgs.msg import String

# Private diagnostic topic, never used by the pipeline.
TOPIC = "/ctrl_weld/doctor_loopback"
TIMEOUT_S = 10.0


def main() -> int:
    """Publish on a private topic and require one message to come back."""
    rclpy.init()
    node: Node | None = None
    try:
        node = rclpy.create_node("ctrl_weld_doctor")
        received: list[str] = []
        node.create_subscription(
            String, TOPIC, lambda msg: received.append(msg.data), 10
        )
        publisher = node.create_publisher(String, TOPIC, 10)

        deadline = time.monotonic() + TIMEOUT_S
        next_publish = 0.0
        while not received and time.monotonic() < deadline:
            now = time.monotonic()
            if now >= next_publish:
                publisher.publish(String(data="ok"))
                next_publish = now + 0.5
            rclpy.spin_once(node, timeout_sec=0.1)

        if not received:
            print(f"loopback: FAIL (no message on {TOPIC} within {TIMEOUT_S:g}s)")
            return 1
        print(f"loopback: PASS (received {received[0]!r} on {TOPIC})")
        return 0
    finally:
        if node is not None:
            node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    sys.exit(main())

"""Worker workflow web UI (docs/web_ui.md): backend, local HTTP server, static page.

``python -m ctrl_weld.ui --fake`` runs it with a robot-free FakeCell (no ROS);
the sim uses the ``ctrl_weld_job`` ROS node.
"""

from ctrl_weld.ui.backend import Backend, BadRequest, compact_view
from ctrl_weld.ui.server import UiServer, serve

__all__ = ["Backend", "BadRequest", "UiServer", "compact_view", "serve"]

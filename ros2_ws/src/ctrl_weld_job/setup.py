from glob import glob

from setuptools import setup

PACKAGE = "ctrl_weld_job"

setup(
    name=PACKAGE,
    version="0.1.0",
    packages=[PACKAGE],
    data_files=[
        ("share/ament_index/resource_index/packages", [f"resource/{PACKAGE}"]),
        (f"share/{PACKAGE}", ["package.xml"]),
        (f"share/{PACKAGE}/launch", glob("launch/*.launch.py")),
        # Plain `#!/usr/bin/env python3` script (venv python on PATH), see AGENTS.md.
        (f"lib/{PACKAGE}", ["scripts/job_node"]),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="ctrl_weld",
    maintainer_email="noreply@example.com",
    description="Worker workflow job node (executor + web UI).",
    license="Apache-2.0",
    tests_require=["pytest"],
)

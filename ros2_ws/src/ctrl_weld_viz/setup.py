from glob import glob

from setuptools import setup

PACKAGE = "ctrl_weld_viz"

setup(
    name=PACKAGE,
    version="0.1.0",
    packages=[PACKAGE],
    data_files=[
        ("share/ament_index/resource_index/packages", [f"resource/{PACKAGE}"]),
        (f"share/{PACKAGE}", ["package.xml"]),
        (f"share/{PACKAGE}/launch", glob("launch/*.launch.py")),
        # Executables as plain scripts with `#!/usr/bin/env python3`: the
        # image venv (rerun-sdk, open3d, ...) is the python3 on PATH, while
        # console_scripts would be pinned to /usr/bin/python3 by colcon.
        (f"lib/{PACKAGE}", ["scripts/twin_node", "scripts/twin_fake_sources"]),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="ctrl_weld",
    maintainer_email="noreply@example.com",
    description="Live Rerun digital twin node for the ctrl_weld cell.",
    license="Apache-2.0",
    tests_require=["pytest"],
)

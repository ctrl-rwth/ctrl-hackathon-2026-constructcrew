from glob import glob

from setuptools import setup

PACKAGE = "ctrl_weld_localization"

setup(
    name=PACKAGE,
    version="0.1.0",
    packages=[PACKAGE],
    data_files=[
        ("share/ament_index/resource_index/packages", [f"resource/{PACKAGE}"]),
        (f"share/{PACKAGE}", ["package.xml"]),
        (f"share/{PACKAGE}/launch", glob("launch/*.launch.py")),
        # Plain `#!/usr/bin/env python3` scripts: the image venv (open3d, scipy)
        # is the python3 on PATH; console_scripts would pin /usr/bin/python3.
        (
            f"lib/{PACKAGE}",
            ["scripts/localize_node", "scripts/loc_smoke", "scripts/ui_node"],
        ),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="ctrl_weld",
    maintainer_email="noreply@example.com",
    description="Cage localization node for the ctrl_weld cell.",
    license="Apache-2.0",
    tests_require=["pytest"],
)

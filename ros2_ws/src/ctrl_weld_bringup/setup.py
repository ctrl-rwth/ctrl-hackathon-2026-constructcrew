from glob import glob

from setuptools import setup

PACKAGE = "ctrl_weld_bringup"

setup(
    name=PACKAGE,
    version="0.1.0",
    packages=[],
    data_files=[
        ("share/ament_index/resource_index/packages", [f"resource/{PACKAGE}"]),
        (f"share/{PACKAGE}", ["package.xml"]),
        (f"share/{PACKAGE}/launch", glob("launch/*.launch.py")),
        (f"share/{PACKAGE}/rapid", glob("rapid/*.mod")),
        # Plain #!/usr/bin/env python3 scripts (AGENTS.md "ament_python executables").
        (
            f"lib/{PACKAGE}",
            [
                "scripts/jog_joint",
                "scripts/camera_snapshot",
                "scripts/activation_gate",
                "scripts/egm_safety_test.sh",
            ],
        ),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="ctrl_weld",
    maintainer_email="noreply@example.com",
    description="Launch files for the ctrl_weld cell.",
    license="Apache-2.0",
    tests_require=["pytest"],
)

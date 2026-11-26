from setuptools import setup

PACKAGE = "ctrl_weld_sim"

setup(
    name=PACKAGE,
    version="0.1.0",
    packages=[PACKAGE],
    data_files=[
        ("share/ament_index/resource_index/packages", [f"resource/{PACKAGE}"]),
        (f"share/{PACKAGE}", ["package.xml"]),
        # Executables as plain scripts with `#!/usr/bin/env python3`: the image
        # venv (mujoco, scipy) is the python3 on PATH, while console_scripts
        # would be pinned to /usr/bin/python3 by colcon.
        (
            f"lib/{PACKAGE}",
            ["scripts/sim_node", "scripts/sim_viewer", "scripts/sim_smoke"],
        ),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="ctrl_weld",
    maintainer_email="noreply@example.com",
    description="MuJoCo cell simulation node for ctrl_weld.",
    license="Apache-2.0",
    tests_require=["pytest"],
)

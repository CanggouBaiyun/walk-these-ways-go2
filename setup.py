from setuptools import find_packages, setup


setup(
    name="wtw-go2-repro",
    version="0.1.0",
    description="Independent Walk These Ways reproduction on Unitree Go2",
    url="https://github.com/CanggouBaiyun/walk-these-ways-go2",
    license="MIT",
    packages=find_packages(exclude=("tests", "tests.*")),
    python_requires=">=3.8",
    extras_require={"model-check": ["mujoco"]},
)

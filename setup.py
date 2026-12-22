#!/usr/bin/env python
from pathlib import Path

from setuptools import find_packages, setup

HERE = Path(__file__).resolve().parent
VERSION = "1.0.0"
AUTHOR = "Pascal Wolf"
AUTHOR_EMAIL = "wolf@physik.uni-bonn.de"

requirements = [
    line.strip()
    for line in (HERE / "requirements.txt").read_text(encoding="utf-8").splitlines()
    if line.strip() and not line.strip().startswith("#")
]

setup(
    name="irrad_spectroscopy",
    version=VERSION,
    description=(
        "Gamma and X-ray spectroscopy as well as dose rate calculations of "
        "radioactive samples."
    ),
    long_description=(HERE / "README.md").read_text(encoding="utf-8"),
    long_description_content_type="text/markdown",
    url="https://github.com/SiLab-Bonn/irrad_spectroscopy",
    license="MIT License",
    author=AUTHOR,
    maintainer=AUTHOR,
    author_email=AUTHOR_EMAIL,
    maintainer_email=AUTHOR_EMAIL,
    packages=find_packages(include=["irrad_spectroscopy", "irrad_spectroscopy.*"]),
    package_data={"irrad_spectroscopy": [
        "tables/*.yaml",
        "configs/*.yaml",
        "templates/hiskp/*.tex",
    ]},
    include_package_data=True,
    install_requires=requirements,
    extras_require={
        "examples": ["jupyter", "pandas"],
        "test": ["pytest"],
    },
    entry_points={
        "console_scripts": [
            "irrad-analyse-folder=irrad_spectroscopy.cli:main",
            "irrad-summarize-folder=irrad_spectroscopy.summary:main",
        ],
    },
    python_requires=">=3.8",
    keywords=["silicon", "irradiation", "radioactivity", "gamma", "spectroscopy"],
    classifiers=[
        "Development Status :: 4 - Beta",
        "Intended Audience :: Science/Research",
        "License :: OSI Approved :: MIT License",
        "Programming Language :: Python :: 3",
        "Topic :: Scientific/Engineering :: Physics",
    ],
    platforms="any",
    zip_safe=False,
)

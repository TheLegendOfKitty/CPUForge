#!/usr/bin/env python3
"""
CPUForge: LLM-Driven CPU Kernel Optimization Framework
"""

from setuptools import setup, find_packages
from pathlib import Path

# Read the contents of README file
this_directory = Path(__file__).parent
long_description = ""
readme_file = this_directory / "README.md"
if readme_file.exists():
    long_description = readme_file.read_text(encoding="utf-8")

setup(
    name="cpuforge",
    version="1.0.0",
    author="CPUForge Team",
    description="LLM-driven framework for automatic CPU kernel optimization",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/yourusername/cpuforge",
    packages=find_packages(exclude=["tests", "tests.*"]),
    python_requires=">=3.8",
    install_requires=[
        "numpy>=1.21.0",
        "scipy>=1.7.0",
        "pydantic>=2.0.0",
        "jsonschema>=4.0.0",
        "requests>=2.28.0",
        "tenacity>=8.0.0",
        "openai>=1.0.0",
        "click>=8.0.0",
        "pyyaml>=6.0",
        "tqdm>=4.62.0",
        "rich>=13.0.0",
    ],
    extras_require={
        "dev": [
            "pytest>=7.0.0",
            "pytest-cov>=3.0.0",
            "pytest-mock>=3.6.0",
            "black>=22.0.0",
            "mypy>=0.950",
            "flake8>=4.0.0",
            "types-PyYAML>=6.0.0",
            "types-requests>=2.28.0",
        ],
    },
    entry_points={
        "console_scripts": [
            "cpuforge=scripts.run_optimization:main",
        ],
    },
    classifiers=[
        "Development Status :: 3 - Alpha",
        "Intended Audience :: Developers",
        "Topic :: Software Development :: Code Generators",
        "Topic :: System :: Hardware",
        "License :: OSI Approved :: MIT License",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.8",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
    ],
    keywords="cpu optimization kernel llm machine-learning performance",
    project_urls={
        "Bug Reports": "https://github.com/yourusername/cpuforge/issues",
        "Source": "https://github.com/yourusername/cpuforge",
    },
)

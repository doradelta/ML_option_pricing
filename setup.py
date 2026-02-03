"""
Options ML Project Setup
"""

from setuptools import setup, find_packages

with open("README.md", "r", encoding="utf-8") as fh:
    long_description = fh.read()

with open("requirements.txt", "r", encoding="utf-8") as fh:
    requirements = [line.strip() for line in fh if line.strip() and not line.startswith("#")]

setup(
    name="options-ml-project",
    version="1.0.0",
    author="Options ML Team",
    author_email="team@optionsml.com",
    description="ML-based options strategy prediction using Natenberg's principles",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/optionsml/options-ml-project",
    packages=find_packages(where="src"),
    package_dir={"": "src"},
    classifiers=[
        "Development Status :: 4 - Beta",
        "Intended Audience :: Financial and Insurance Industry",
        "Intended Audience :: Developers",
        "License :: OSI Approved :: MIT License",
        "Operating System :: OS Independent",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "Programming Language :: Python :: 3.12",
        "Topic :: Office/Business :: Financial :: Investment",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
    ],
    python_requires=">=3.10",
    install_requires=[
        "numpy>=1.24.0",
        "pandas>=2.0.0",
        "scipy>=1.10.0",
        "scikit-learn>=1.2.0",
        "xgboost>=1.7.0",
        "lightgbm>=4.0.0",
        "matplotlib>=3.7.0",
        "pyyaml>=6.0",
        "fastapi>=0.100.0",
        "pydantic>=2.0.0",
    ],
    extras_require={
        "dev": [
            "pytest>=7.3.0",
            "pytest-cov>=4.1.0",
            "black>=23.3.0",
            "isort>=5.12.0",
            "mypy>=1.3.0",
            "flake8>=6.0.0",
        ],
        "deep-learning": [
            "torch>=2.0.0",
        ],
        "data-sources": [
            "yfinance>=0.2.18",
            "fredapi>=0.5.1",
        ],
        "full": [
            "torch>=2.0.0",
            "yfinance>=0.2.18",
            "fredapi>=0.5.1",
            "catboost>=1.2",
            "hmmlearn>=0.3.0",
            "plotly>=5.14.0",
        ],
    },
    entry_points={
        "console_scripts": [
            "options-ml=src.cli:main",
            "generate-visuals=scripts.generate_visualizations:main",
        ],
    },
    include_package_data=True,
    package_data={
        "": ["configs/*.yaml"],
    },
)

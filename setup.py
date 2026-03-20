"""
ClinicalLens — Setup configuration
"""
from setuptools import setup, find_packages

setup(
    name="clinicallens",
    version="0.1.0",
    description="Clinical Note NLP Classifier for Phenotype & Diagnostic Correlation",
    author="ClinicalLens Team",
    packages=find_packages(where="src"),
    package_dir={"": "src"},
    python_requires=">=3.10",
    install_requires=[
        "transformers>=4.38.0",
        "torch>=2.2.0",
        "spacy>=3.7.0",
        "fastapi>=0.110.0",
        "streamlit>=1.32.0",
    ],
    extras_require={
        "dev": ["pytest>=8.1.0", "pytest-cov>=4.1.0"],
    },
    entry_points={
        "console_scripts": [
            "clinicallens-api=src.api.main:start",
            "clinicallens-dashboard=dashboard.app:main",
        ],
    },
)

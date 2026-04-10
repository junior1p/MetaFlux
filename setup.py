from setuptools import setup, find_packages

setup(
    name="metaflux",
    version="0.1.0",
    description="Genome-Scale Metabolic Network Analysis Engine — pure Python FBA/FVA/KO/13C-MFA",
    long_description=open("README.md").read(),
    long_description_content_type="text/markdown",
    author="MetaFlux Authors",
    license="Apache 2.0",
    packages=find_packages(),
    python_requires=">=3.9",
    install_requires=[
        "numpy>=1.24",
        "scipy>=1.10",
        "pandas>=1.5",
        "plotly>=5.15",
    ],
    extras_require={
        "dev": ["pytest", "pytest-cov"],
    },
    entry_points={
        "console_scripts": [
            "metaflux=metaflux.orchestrate:run_metaflux",
        ],
    },
)

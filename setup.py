from setuptools import find_packages, setup

with open("README.md", "r", encoding="utf-8") as f:
    long_description = f.read()

with open("requirements.txt", "r", encoding="utf-8") as f:
    requirements = [
        line.strip()
        for line in f
        if line.strip() and not line.strip().startswith("#")
    ]

setup(
    name="urdu-mental-health-classification",
    version="1.0.0",
    description=(
        "Attention-fused dual-embedding hybrid DNN + ML ensemble "
        "for Urdu mental-health classification (frozen and fine-tuned arms)."
    ),
    long_description=long_description,
    long_description_content_type="text/markdown",
    author="Research team",
    python_requires=">=3.8",
    packages=find_packages(include=["src", "src.*"]),
    install_requires=requirements,
    entry_points={
        "console_scripts": [
            "urdu-mh=main:main",
        ],
    },
    classifiers=[
        "Programming Language :: Python :: 3",
        "License :: OSI Approved :: MIT License",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
    ],
)

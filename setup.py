from setuptools import setup, find_packages


from pathlib import Path

ROOT = Path(__file__).resolve().parent
readme = (ROOT / "README.md").read_text(encoding="utf-8")
requirements = [
    line.strip() for line in (ROOT / "requirements.txt").read_text(encoding="utf-8").splitlines()
    if line.strip() and not line.lstrip().startswith("#")
]

setup(
    name="geo_ita",
    version="0.0.1",
    author="Stefano Gelli",
    author_email="stefano.mat92@gmail.com",
    description="A package for geo analysis for Italy",
    long_description=readme,
    long_description_content_type="text/markdown",
    url="https://github.com/stefanogelli92/geo_ita.git",
    packages=find_packages(),
    install_requires=requirements,
    include_package_data=True,
    package_data={
            "geo_ita": ["data_sources/*.*"]
        },
    classifiers=[
        "Programming Language :: Python :: 3",
    ],
)
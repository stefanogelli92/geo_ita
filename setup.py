from setuptools import setup, find_packages


from pathlib import Path

ROOT = Path(__file__).resolve().parent
readme = (ROOT / "README.md").read_text(encoding="utf-8")
readme = readme.replace("](docs/", "](https://github.com/stefanogelli92/geo_ita/blob/dev/docs/")
readme = readme.replace("](Test/", "](https://raw.githubusercontent.com/stefanogelli92/geo_ita/dev/Test/")
readme = readme.replace("](LICENSE)", "](https://github.com/stefanogelli92/geo_ita/blob/dev/LICENSE)")
readme = readme.replace('src="docs/assets/', 'src="https://raw.githubusercontent.com/stefanogelli92/geo_ita/dev/docs/assets/')
requirements = [
    line.strip() for line in (ROOT / "requirements.txt").read_text(encoding="utf-8").splitlines()
    if line.strip() and not line.lstrip().startswith("#")
]

setup(
    name="geo_ita",
    version="0.4.0rc4",
    author="Stefano Gelli",
    license="MIT AND CC-BY-4.0",
    license_files=["LICENSE", "docs/DATA_SOURCES.txt"],
    description="Italian geographic data, administrative matching and spatial analysis",
    long_description=readme,
    long_description_content_type="text/markdown",
    url="https://github.com/stefanogelli92/geo_ita.git",
    packages=find_packages(include=["geo_ita", "geo_ita.*"]),
    python_requires=">=3.11,<3.13",
    install_requires=requirements,
    extras_require={"polars": ["polars>=1.24,<3"], "basemap": ["contextily"], "density": ["geoplot", "scikit-learn"]},
    include_package_data=False,
    package_data={"geo_ita": ["_postal_data/garda.zip", "_snapshot/*.json", "_snapshot/anpr.csv", "_snapshot/*.txt",
                              "_snapshot/comuni/*", "_snapshot/province/*", "_snapshot/regioni/*"]},
    entry_points={"console_scripts": ["geo-ita-update=geo_ita.update_istat:main"]},
    classifiers=["Programming Language :: Python :: 3.11", "Programming Language :: Python :: 3.12"],
)

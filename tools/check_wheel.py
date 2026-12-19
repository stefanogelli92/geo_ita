"""Install a local wheel in a disposable environment and test it offline."""
from pathlib import Path
import argparse
import os
import subprocess
import tempfile
import venv


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wheel", type=Path)
    args = parser.parse_args()
    wheel = args.wheel.resolve(strict=True)
    if wheel.suffix != ".whl":
        parser.error("Provide a local .whl file")
    smoke = Path(__file__).resolve().with_name("smoke_release.py")
    with tempfile.TemporaryDirectory() as folder:
        env = Path(folder)
        venv.create(env, with_pip=True)
        python = env / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
        for cmd in (["-m", "pip", "install", str(wheel)], ["-m", "pip", "check"], [str(smoke)]):
            subprocess.run([str(python), "-I", *cmd], check=True, cwd=env)


if __name__ == "__main__":
    main()

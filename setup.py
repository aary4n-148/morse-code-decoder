from setuptools import setup, find_packages
import os

def read_readme():
    path = os.path.join(os.path.dirname(__file__), 'README.md')
    if os.path.exists(path):
        with open(path, 'r', encoding='utf-8') as f:
            return f.read()
    return ""

def read_requirements():
    path = os.path.join(os.path.dirname(__file__), 'requirements.txt')
    if os.path.exists(path):
        with open(path, 'r') as f:
            return [line.strip() for line in f if line.strip() and not line.startswith('#')]
    return []

setup(
    name="morse-code-decoder",
    version="1.0.0",
    author="Aarya",
    description="Morse code decoder using signal processing and HMM",
    long_description=read_readme(),
    long_description_content_type="text/markdown",
    packages=find_packages(where="src"),
    package_dir={"": "src"},
    python_requires=">=3.8",
    install_requires=read_requirements(),
)
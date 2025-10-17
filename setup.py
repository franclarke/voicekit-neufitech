"""
Setup script for VoiceKit package.
"""

from setuptools import setup, find_packages

with open("README.md", "r", encoding="utf-8") as fh:
    long_description = fh.read()

setup(
    name="voicekit-neufitech",
    version="0.1.0",
    author="Fran + equipo",
    description="Personalized voice cloning system for AAC applications",
    long_description=long_description,
    long_description_content_type="text/markdown",
    packages=find_packages(),
    classifiers=[
        "Development Status :: 3 - Alpha",
        "Intended Audience :: Healthcare Industry",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
    ],
    python_requires=">=3.10",
    install_requires=[
        "torch>=2.0.0",
        "torchaudio>=2.0.0",
        "librosa>=0.10.0",
        "soundfile>=0.12.0",
        "webrtcvad>=2.0.10",
        "pyloudnorm>=0.1.0",
        "numpy>=1.24.0",
        "scipy>=1.10.0",
        "noisereduce>=3.0.0",
        "typer>=0.9.0",
        "rich>=13.0.0",
        "PyYAML>=6.0.0",
        "python-dotenv>=1.0.0",
    ],
    extras_require={
        "dev": [
            "pytest>=7.4.0",
            "pytest-cov>=4.1.0",
            "black>=23.0.0",
            "flake8>=6.0.0",
            "mypy>=1.5.0",
        ],
    },
    entry_points={
        "console_scripts": [
            "voicekit=ml.main:app",
        ],
    },
)

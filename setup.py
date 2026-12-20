from setuptools import setup, find_packages
from pathlib import Path

# Read README for long description
readme_file = Path(__file__).parent / "README.md"
long_description = readme_file.read_text(encoding="utf-8") if readme_file.exists() else ""

setup(
    name="spef-phixer",
    version="1.1.2",
    author="Toru Nagasaka",
    author_email="toru-ngy@umin.ac.jp",
    description=(
        "Spatially-extended Flow Phixer (SpeF-Phixer) for spatially resolved "
        "directional gene-dependency inference"
    ),
    long_description=long_description,
    long_description_content_type="text/markdown",
    license="CC BY-NC 4.0",
    url="https://github.com/nagasakatoru/spef-phixer-jupyter",
    packages=find_packages(),
    classifiers=[
        "Development Status :: 4 - Beta",
        "Intended Audience :: Science/Research",
        "Topic :: Scientific/Engineering :: Bio-Informatics",
        "License :: Other/Proprietary License",  # CC BY-NC 4.0
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "Programming Language :: Python :: 3.12",
    ],
    install_requires=[
        "numpy>=1.23,<2.0",
        "pandas>=1.5",
        "scipy>=1.10",
        "scikit-learn>=1.3",
        "pygam>=0.8.0",
        "matplotlib>=3.7",
        "seaborn>=0.13",
        "pyyaml>=6.0",
        "tqdm>=4.65",
        "opencv-python-headless>=4.7.0",
        "Pillow>=9.5",
        "tifffile>=2023.7.10",      # post-Xenium H&E OME-TIFF (he_overlay)
        # pyarrow 26 requires numpy>=2.0, which contradicts the numpy pin above.
        "pyarrow>=14.0,<26",
        "h5py>=3.8",
        "ipykernel>=6.25",
    ],
    extras_require={
        # Lazy sub-region reads from large pyramidal OME-TIFFs. Without it
        # he_overlay falls back to decoding the whole pyramid level.
        "he": ["zarr>=2.16"],
    },
    # numpy<2.0 ships no wheels for 3.13; 3.8 and 3.9 are end-of-life.
    python_requires=">=3.10,<3.13",
)

import setuptools

with open("../README.md", "r") as f:
    long_description = f.read()

setuptools.setup(
    name="Pietra",
    version="0.0.1",
    author="B. Mary",
    author_email="benjamin.mary@unipd.it",
    description="Python package for managing processing, and visualization of Re della Pietra datasets",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/BenjMy/Re-della-Pietra",
    packages=setuptools.find_packages(),
    classifiers=[
        "Programming Language :: Python :: 3",
        "License :: OSI Approved :: GNU Lesser General Public License " + "v3 (LGPLv3)",
        "Intended Audience :: Science/Research",
        "Operating System :: OS Independent",
    ],
    python_requires='>=3.9',
    install_requires=["numpy", "pandas", "pyvista", "resipy"],
    #dependency_links = ['https://github.com/BenjMy/icsd_dev/tarball/master#egg=icsd_dev-0.1']

) 

"""Sphinx configuration for the assignite documentation."""

import os
from importlib.metadata import version as installed_version

project = "assignite"
author = "Paweł Jarosz"
copyright = "2026, Paweł Jarosz"
release = installed_version("assignite")

# Which entry of the version switcher this build is: "dev" for main, the release otherwise.
# Set by the docs workflow; local builds count as "dev".
docs_version = os.environ.get("DOCS_VERSION", "dev")
version = docs_version

extensions = [
    "myst_parser",
    "numpydoc",
    "sphinx.ext.autodoc",
    "sphinx.ext.autosummary",
    "sphinx.ext.extlinks",
    "sphinx.ext.intersphinx",
    "sphinx.ext.mathjax",
    "sphinx_copybutton",
]

source_suffix = {".rst": "restructuredtext", ".md": "markdown"}
exclude_patterns = ["_build"]

# API pages are generated from the docstrings.
autosummary_generate = True
numpydoc_show_class_members = False
numpydoc_xref_param_type = True
numpydoc_xref_ignore = {"optional", "of", "shape", "or", "default"}

# Links into the documentation of the libraries we mention.
intersphinx_mapping = {
    "python": ("https://docs.python.org/3", None),
    "numpy": ("https://numpy.org/doc/stable", None),
    "scipy": ("https://docs.scipy.org/doc/scipy", None),
}

# :doi:`10.1000/xyz` in docstrings, as in SciPy.
extlinks = {"doi": ("https://doi.org/%s", "doi:%s")}

myst_enable_extensions = ["dollarmath"]

html_theme = "pydata_sphinx_theme"
html_title = "assignite"
html_theme_options = {
    "github_url": "https://github.com/pawel002/assignite",
    "navbar_end": ["version-switcher", "theme-switcher", "navbar-icon-links"],
    "switcher": {
        "json_url": "https://pawel002.github.io/assignite/switcher.json",
        "version_match": docs_version,
    },
    # The switcher file only exists once the site is deployed; don't fetch it while building.
    "check_switcher": False,
    "show_version_warning_banner": True,
}
html_context = {
    "github_user": "pawel002",
    "github_repo": "assignite",
    "github_version": "main",
    "doc_path": "docs",
}


def setup(app):
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))
    from dashboard import add_results

    app.connect("html-page-context", add_results)

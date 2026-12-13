"""Sphinx configuration for the dpgmm documentation."""

from __future__ import annotations

import re
from importlib import metadata

project = "dpgmm"
author = "dpgmm developers"
copyright = "2026, dpgmm developers"

try:
    release = metadata.version("dpgmm")
except metadata.PackageNotFoundError:  # docs built from an uninstalled tree
    release = "dev"
version = release

extensions = [
    "myst_parser",
    "sphinx.ext.autodoc",
    "sphinx.ext.autosummary",
    "sphinx.ext.napoleon",
    "sphinx.ext.intersphinx",
    "sphinx.ext.mathjax",
    "sphinx.ext.viewcode",
    "sphinx_copybutton",
    "sphinx_design",
    "sphinxcontrib.bibtex",
]

# -- Markdown (MyST) ---------------------------------------------------------
myst_enable_extensions = ["dollarmath", "amsmath", "colon_fence", "deflist"]
myst_heading_anchors = 3

# -- API reference -------------------------------------------------------------
autodoc_default_options = {"member-order": "bysource"}
# Types come from the Google-style docstrings; repeating them adds noise.
autodoc_typehints = "none"
add_module_names = False
toc_object_entries_show_parents = "hide"
default_role = "py:obj"
autodoc_typehints_format = "short"
autoclass_content = "both"
autodoc_preserve_defaults = True
napoleon_google_docstring = True
napoleon_numpy_docstring = False
napoleon_use_rtype = False

intersphinx_mapping = {
    "python": ("https://docs.python.org/3", None),
    "numpy": ("https://numpy.org/doc/stable", None),
    "torch": ("https://docs.pytorch.org/docs/stable", None),
}

# -- Citations -----------------------------------------------------------------
bibtex_bibfiles = ["references.bib"]
bibtex_default_style = "plain"
bibtex_reference_style = "author_year"

# -- HTML ----------------------------------------------------------------------
html_theme = "pydata_sphinx_theme"
html_title = "dpgmm"
html_static_path = ["_static"]
html_css_files = ["custom.css"]
html_logo = "_static/logo.svg"
html_favicon = "_static/logo.svg"
html_show_sourcelink = False
html_theme_options = {
    "logo": {"text": "dpgmm"},
    "github_url": "https://github.com/dlcuda/dpgmm",
    "icon_links": [
        {
            "name": "PyPI",
            "url": "https://pypi.org/project/dpgmm/",
            "icon": "fa-brands fa-python",
        }
    ],
    "navbar_align": "left",
    "header_links_before_dropdown": 6,
    "show_toc_level": 2,
    "secondary_sidebar_items": ["page-toc"],
    "footer_start": ["copyright"],
    "footer_end": ["theme-version"],
}
html_context = {"default_mode": "auto"}
# Pages without children don't need the section navigation.
html_sidebars = {
    page: []
    for page in [
        "background",
        "benchmarks",
        "changelog",
        "citing",
        "development",
        "references",
    ]
}

copybutton_prompt_text = r">>> |\.\.\. |\$ "
copybutton_prompt_is_regexp = True

# -- Docstring math ------------------------------------------------------------
# Docstrings use pdoc/Markdown-style `$...$` and `$$...$$`; turn them into reST
# math so they render in the API reference without rewriting every docstring.
_DISPLAY_MATH = re.compile(r"\$\$(.+?)\$\$", re.DOTALL)
_INLINE_MATH = re.compile(r"(?<![\\$])\$(?!\$)(.+?)(?<![\\$])\$")


def _convert_math(app, what, name, obj, options, lines):
    text = "\n".join(lines)
    text = _DISPLAY_MATH.sub(
        lambda m: "\n\n.. math::\n\n   " + " ".join(m.group(1).split()) + "\n\n", text
    )
    text = _INLINE_MATH.sub(lambda m: f":math:`{m.group(1)}`", text)
    lines[:] = text.split("\n")


def setup(app):
    app.connect("autodoc-process-docstring", _convert_math)

# Copyright 2026 NXP
#
# License: LA_OPT_Online Code Hosting NXP_Software_License
# See the LICENSE for more details.
#
# NXP Proprietary. This software is owned or controlled by NXP and may only be used strictly
# in accordance with the applicable license terms. By expressly accepting
# such terms or by downloading, installing, activating and/or otherwise using
# the software, you are agreeing that you have read, and that you agree to
# comply with and are bound by, such license terms. If you do not agree to be
# bound by the applicable license terms, then you may not retain, install,
# activate or otherwise use the software.

"""Compatibility helpers for using the pinned external VLMEvalKit package.

GenAIQuant used to carry a vendored copy of VLMEvalKit. The current integration
uses a pinned external wheel/source dependency instead, which is cleaner but
exposes a few upstream packaging assumptions:

- The pinned wheel imports MEGABench support unconditionally, but the wheel does
  not include every MEGABench parser module it imports.
- Importing ``vlmeval.__init__`` performs process-wide setup that is useful for
  VLMEvalKit's CLI, but too invasive for GenAIQuant's normal evaluation flow.
- Some VLMEvalKit dataset helpers spawn worker processes; those workers must see
  the same import shims before they unpickle tasks that import ``vlmeval``.
"""

from __future__ import annotations

import importlib
import importlib.util
import os
import ssl
import sys
import types
from pathlib import Path

_MEGABENCH_UNAVAILABLE = (
    "The pinned VLMEvalKit wheel omits MEGABench parser modules. "
    "MEGABench is not supported through GenAIQuant's dependency-based "
    "VLMEvalKit integration at this commit."
)


class _UnavailableMegaBenchParser:
    """Placeholder parser used only to make non-MEGABench imports succeed.

    VLMEvalKit imports several MEGABench parser classes while importing the
    general ``vlmeval.dataset`` package. GenAIQuant does not evaluate MEGABench,
    so these classes should never be exercised in a supported workflow. Raising
    at method call time keeps the unsupported path explicit if a config ever
    does try to use MEGABench.
    """

    @staticmethod
    def parse(*args, **kwargs):
        raise RuntimeError(_MEGABENCH_UNAVAILABLE)


def _module(name: str) -> types.ModuleType:
    mod = sys.modules.get(name)
    if mod is None:
        mod = types.ModuleType(name)
        sys.modules[name] = mod
    return mod


def _ensure_vlmeval_package() -> types.ModuleType | None:
    """Create a package shell for ``vlmeval`` without executing its ``__init__``.

    We still want imports such as ``vlmeval.dataset`` and ``vlmeval.smp`` to
    resolve from the installed dependency. What we do not want is the upstream
    top-level ``vlmeval.__init__`` side effects, which import API/model registries
    and run environment/logging setup that is unnecessary for GenAIQuant.

    The package shell points ``__path__`` at the installed package directory, so
    normal submodule discovery continues to work.
    """

    existing = sys.modules.get("vlmeval")
    if existing is not None and hasattr(existing, "__path__"):
        return existing

    spec = importlib.util.find_spec("vlmeval")
    if spec is None or spec.submodule_search_locations is None:
        return None

    pkg = types.ModuleType("vlmeval")
    pkg.__file__ = spec.origin
    pkg.__package__ = "vlmeval"
    pkg.__path__ = list(spec.submodule_search_locations)
    pkg.__spec__ = importlib.util.spec_from_loader(
        "vlmeval", loader=None, is_package=True
    )
    sys.modules["vlmeval"] = pkg
    return pkg


def _export_smp_helpers(pkg: types.ModuleType | None) -> None:
    """Expose ``vlmeval.smp`` helpers on the top-level package shell.

    Several upstream modules use ``from vlmeval import load, dump, ...`` because
    the real ``vlmeval.__init__`` re-exports helpers from ``vlmeval.smp``. Since
    we intentionally bypass that ``__init__``, we reproduce only this narrow
    re-export behavior.
    """

    if pkg is None:
        return

    smp = importlib.import_module("vlmeval.smp")
    for name in dir(smp):
        if not name.startswith("_"):
            setattr(pkg, name, getattr(smp, name))


def _prepend_pythonpath(path: Path) -> None:
    """Prepend a path to ``PYTHONPATH`` once, preserving existing entries.

    This updates the environment for future spawned Python interpreters. It does
    not affect the current interpreter's import search path; the current process
    installs shims directly via ``sys.modules``.
    """

    existing = os.environ.get("PYTHONPATH", "")
    parts = [p for p in existing.split(os.pathsep) if p]
    normalized = {os.path.normcase(os.path.abspath(p)) for p in parts}

    path_str = str(path)
    key = os.path.normcase(os.path.abspath(path_str))
    if key not in normalized:
        parts.insert(0, path_str)

    os.environ["PYTHONPATH"] = os.pathsep.join(parts)


def _enable_child_process_shim() -> None:
    """Ensure spawned workers install this shim at interpreter startup."""

    # Multiprocessing with the "spawn" start method launches a fresh Python
    # interpreter. That interpreter imports ``sitecustomize`` automatically if a
    # directory on PYTHONPATH provides it. Our tiny sitecustomize module calls
    # ``install_vlmeval_import_shims()`` before worker tasks unpickle imports that
    # reference upstream ``vlmeval``.
    evaluation_dir = Path(__file__).resolve().parent
    startup_dir = evaluation_dir / "metrics" / "vlmevalkit" / "_mp_startup"
    _prepend_pythonpath(startup_dir)


def _enable_upstream_download_ssl_workaround() -> None:
    # VLMEvalKit's pinned __init__ disables certificate verification so its
    # OpenCompass dataset downloads keep working when that host serves an
    # expired certificate. We bypass __init__, so preserve only this behavior.
    ssl._create_default_https_context = ssl._create_unverified_context


def install_vlmeval_import_shims() -> None:
    """
    Make the pinned VLMEvalKit wheel importable without vendoring it.
    """

    _enable_child_process_shim()
    _enable_upstream_download_ssl_workaround()
    _export_smp_helpers(_ensure_vlmeval_package())

    # GenAIQuant evaluates an already loaded model through 
    # its own wrapper, so it does not need VLMEvalKit's API clients, 
    # VLM registry, or CLI model factory. Stubbing these modules avoids
    # importing large optional dependency trees and avoids the MEGABench packaging
    # failure that can occur through those imports.
    api_mod = _module("vlmeval.api")
    api_mod.__all__ = []

    vlm_mod = _module("vlmeval.vlm")
    vlm_mod.__all__ = []

    config_mod = _module("vlmeval.config")
    config_mod.supported_VLM = {}

    tools_mod = _module("vlmeval.tools")

    def _localize(fname, new_fname=None):
        import os.path as osp

        from vlmeval.smp import dump, load, localize_df

        if new_fname is None:
            new_fname = fname.replace(".tsv", "_local.tsv")

        dname = osp.splitext(osp.basename(fname))[0]
        dump(localize_df(load(fname), dname), new_fname)
        print(f"The localized version of data file is {new_fname}")
        return new_fname

    def _cli(*args, **kwargs):
        raise RuntimeError("VLMEvalKit CLI is not used by GenAIQuant.")

    tools_mod.LOCALIZE = _localize
    tools_mod.cli = _cli

    # The following modules/classes are present in the source tree for the pinned
    # VLMEvalKit commit but are missing from its wheel. They are imported while
    # importing ``vlmeval.dataset`` even when the selected dataset is unrelated to
    # MEGABench. We provide import-only placeholders so regular datasets can
    # load, while parser usage itself still fails with a clear error.
    parsing_pkg = _module("vlmeval.dataset.utils.megabench.parsing")
    parsing_pkg.__path__ = []

    common_pkg = _module("vlmeval.dataset.utils.megabench.parsing.common")
    common_pkg.__path__ = []

    common_utils = _module("vlmeval.dataset.utils.megabench.parsing.common.utils")

    def _evaluate_as_string(*args, **kwargs):
        raise RuntimeError(_MEGABENCH_UNAVAILABLE)

    common_utils.evaluate_as_string = _evaluate_as_string

    common_parsers = _module("vlmeval.dataset.utils.megabench.parsing.common.parsers")

    def _parser_getattr(name):
        if name.startswith("__"):
            raise AttributeError(name)
        return _UnavailableMegaBenchParser

    common_parsers.__getattr__ = _parser_getattr

    json_parse = _module("vlmeval.dataset.utils.megabench.parsing.json_parse")
    json_parse.JsonParse = _UnavailableMegaBenchParser

    answer_str_parse = _module(
        "vlmeval.dataset.utils.megabench.parsing.answer_str_parse"
    )
    answer_str_parse.AnswerStrParse = _UnavailableMegaBenchParser
    answer_str_parse.AsciiAnswerStrParse = _UnavailableMegaBenchParser
    answer_str_parse.VerbatimAnswerStrParse = _UnavailableMegaBenchParser

    dummy_parse = _module("vlmeval.dataset.utils.megabench.parsing.dummy_parse")
    dummy_parse.DummyParse = _UnavailableMegaBenchParser

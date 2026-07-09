"""
SCM product SDK.
"""

from importlib.metadata import PackageNotFoundError, version

from src.integrations.langchain_adapter import SCMClient

from .runtime import SCMEngine, list_profiles

try:
    __version__ = version("scm-memory")
except PackageNotFoundError:  # source checkout, before a wheel is installed
    __version__ = "0.9.2"

__all__ = ["SCMClient", "SCMEngine", "list_profiles", "__version__"]

"""Public SCM product SDK."""

from src.integrations.langchain_adapter import SCMClient
from src.version import __version__

from .context import SCMContext
from .embedded import SCM, SCMIdentityError, SCMUser
from .runtime import SCMEngine, list_profiles

SCMRemoteClient = SCMClient

__all__ = [
    "SCM",
    "SCMClient",
    "SCMContext",
    "SCMEngine",
    "SCMIdentityError",
    "SCMRemoteClient",
    "SCMUser",
    "list_profiles",
    "__version__",
]

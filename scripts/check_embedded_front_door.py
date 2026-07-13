"""Reject server-dependent claims from SCM's primary product path."""
from __future__ import annotations

from pathlib import Path
import re


ROOT = Path(__file__).resolve().parents[1]
PRIMARY = [
    ROOT / "README.md",
    ROOT / "docs" / "GETTING_STARTED.md",
    ROOT / "docs" / "LANGCHAIN_GUIDE.md",
    ROOT / "examples" / "01_quickstart.py",
    ROOT / "examples" / "03_agent_integration.py",
    ROOT / "examples" / "04_langchain_agent.py",
]
FORBIDDEN = re.compile(
    r"\bbase_url\b|\blocalhost\b|127\.0\.0\.1|\bscm\s+serve\b|\bSCMClient\b|\bSCMEngine\b",
    re.IGNORECASE,
)


def main() -> int:
    failures = []
    for path in PRIMARY:
        text = path.read_text(encoding="utf-8")
        match = FORBIDDEN.search(text)
        if match:
            line = text.count("\n", 0, match.start()) + 1
            failures.append(f"{path.relative_to(ROOT)}:{line}: {match.group(0)}")
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    if "from scm import SCM" not in readme:
        failures.append("README.md: missing embedded SCM import")
    if failures:
        raise SystemExit(
            "primary product surface requires a server or legacy client:\n"
            + "\n".join(failures)
        )
    print("embedded front door: URL-free")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""
Who may read what. STAND-IN FOR REAL AUTH: the role comes from the X-User-Role request
header, which any caller can set. In production the role must come from a verified identity
(e.g. a signed token from the company's identity provider), never from a plain header.

Documents carry tags (manifest.json -> documents.allowed_roles). A role sees every document
that has at least one of the role's tags:

    all  -> documents tagged "all"
    hr   -> documents tagged "all" or "hr"
"""

from typing import Tuple

DEFAULT_ROLE = "all"
ROLE_TAGS = {
    "all": ("all",),
    "hr": ("all", "hr"),
}


def tags_for(role: str) -> Tuple[str, ...]:
    """The document tags `role` may read. Unknown roles are an error, never a default:
    a typo must not silently fall back to some level of access."""
    try:
        return ROLE_TAGS[role]
    except KeyError:
        raise ValueError(f"unknown role {role!r}; valid roles: {sorted(ROLE_TAGS)}") from None

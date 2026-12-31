import ipaddress
import os
import socket
from urllib.parse import urlparse

_NON_PRODUCTION_ENVS = frozenset({"development", "dev", "local", "test"})
_TRUTHY_VALUES = frozenset({"1", "true", "yes", "on"})


def _is_insecure_clip_url_allowed() -> bool:
    """Allow http:// and private IPs only when explicitly opted-in outside production."""
    env = (os.getenv("ENVIRONMENT") or "production").strip().lower()
    if env not in _NON_PRODUCTION_ENVS:
        return False
    flag = (os.getenv("ALLOW_INSECURE_CLIP_URL") or "").strip().lower()
    return flag in _TRUTHY_VALUES


def get_allowed_clip_url_hosts() -> tuple[str, ...]:
    """Return normalized allowlisted host patterns from ALLOWED_CLIP_URL_HOSTS."""
    raw = os.getenv("ALLOWED_CLIP_URL_HOSTS", "")
    hosts: list[str] = []
    for entry in raw.split(","):
        normalized = entry.strip().lower().rstrip(".")
        if not normalized:
            continue
        # Reject bare wildcards that would allow arbitrary hosts.
        if normalized in {"*", "*.", "."}:
            continue
        hosts.append(normalized)
    return tuple(hosts)


def _host_matches_allowlist(hostname: str, allowed_hosts: tuple[str, ...]) -> bool:
    for pattern in allowed_hosts:
        if pattern.startswith("*."):
            suffix = pattern[1:]  # ".example.com"
            if len(suffix) > 1 and hostname.endswith(suffix):
                return True
        elif pattern.startswith("."):
            if len(pattern) > 1 and hostname.endswith(pattern):
                return True
        elif hostname == pattern:
            return True
    return False


def _validate_ip_address(ip_str: str) -> None:
    """Reject any non-public IP address, including IPv6-mapped IPv4 addresses."""
    try:
        ip = ipaddress.ip_address(ip_str)
    except ValueError as exc:
        raise ValueError("clip_url resolved to an invalid IP address") from exc

    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
        ip = ip.ipv4_mapped

    if (
        ip.is_private
        or ip.is_loopback
        or ip.is_link_local
        or ip.is_multicast
        or ip.is_reserved
        or ip.is_unspecified
        or not ip.is_global
    ):
        raise ValueError("clip_url must resolve to a public IP address")


def validate_clip_url_syntax(clip_url: str) -> str:
    """Validate clip_url scheme, structure, and host allowlist without DNS lookup."""
    if not isinstance(clip_url, str) or not clip_url:
        raise ValueError("clip_url must be a non-empty string")
    if clip_url != clip_url.strip() or any(ord(c) < 0x20 or ord(c) == 0x7F for c in clip_url):
        raise ValueError("clip_url contains invalid characters")

    parsed = urlparse(clip_url)
    allow_insecure = _is_insecure_clip_url_allowed()
    allowed_schemes = ("https", "http") if allow_insecure else ("https",)

    if parsed.scheme.lower() not in allowed_schemes:
        raise ValueError("clip_url must use the https scheme")

    if parsed.username is not None or parsed.password is not None:
        raise ValueError("clip_url must not include credentials")

    if not parsed.hostname:
        raise ValueError("clip_url must include a valid hostname")

    # Validate explicit port if present.
    try:
        _ = parsed.port
    except ValueError as exc:
        raise ValueError("clip_url contains an invalid port") from exc

    hostname = parsed.hostname.lower().rstrip(".")
    allowed_hosts = get_allowed_clip_url_hosts()
    if not allowed_hosts:
        raise ValueError("clip_url host is not allowed")

    if not _host_matches_allowlist(hostname, allowed_hosts):
        raise ValueError("clip_url host is not allowed")

    # If the hostname is an IP literal, immediately validate it unless dev opt-in is active.
    if not allow_insecure:
        try:
            ipaddress.ip_address(hostname)
        except ValueError:
            pass
        else:
            _validate_ip_address(hostname)

    return clip_url


def validate_clip_url(clip_url: str) -> str:
    """Validate clip_url syntax, host allowlist, and resolved public IP addresses."""
    validate_clip_url_syntax(clip_url)

    allow_insecure = _is_insecure_clip_url_allowed()
    parsed = urlparse(clip_url)
    assert parsed.hostname is not None
    hostname = parsed.hostname.lower().rstrip(".")
    port = parsed.port or (443 if parsed.scheme.lower() == "https" else 80)

    try:
        addr_infos = socket.getaddrinfo(hostname, port, type=socket.SOCK_STREAM)
    except OSError as exc:
        raise ValueError("clip_url hostname could not be resolved") from exc

    if not addr_infos:
        raise ValueError("clip_url hostname did not resolve to any address")

    if not allow_insecure:
        for _family, _socktype, _proto, _canonname, sockaddr in addr_infos:
            _validate_ip_address(str(sockaddr[0]))

    return clip_url

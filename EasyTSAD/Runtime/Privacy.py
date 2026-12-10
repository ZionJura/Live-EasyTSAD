"""Remove machine identifiers from portable diagnostics and run metadata."""
import getpass
import ipaddress
import re
import socket
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PRIVATE_KEYS = {"sourcehost", "hostname", "host", "ip", "ipaddress", "username"}
ABSOLUTE = re.compile(
    r"(?<![\w/])/(?!/)(?:[^\s/\"'<>;,]+/)+[^\s\"'<>;,]*"
    r"|\b[A-Za-z]:[\\/][^\s\"'<>;,]+"
)
IP_ADDRESS = re.compile(r"(?<![\w.:])(?:\d{1,3}\.){3}\d{1,3}(?![\w.])"
                        r"|(?<![\w:])(?:[a-fA-F0-9]{0,4}:){2,}[a-fA-F0-9:.]*(?![\w:])")
CREDENTIAL_URL = re.compile(r"(https?://)[^/\s@]+@")
CREDENTIAL = re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----[\s\S]*?-----END [A-Z ]*PRIVATE KEY-----"
                        r"|\b(?:gh[pousr]_|github_pat_|sk-(?:proj-|svcacct-)?)[\w-]{16,}")
PUBLIC_URL = re.compile(r"https?://[^\s\"'<>]+")
MACHINE_NAMES = tuple(dict.fromkeys(filter(None, (socket.gethostname(), getpass.getuser()))))


def _hide_ip(match):
    try:
        ipaddress.ip_address(match[0])
    except ValueError:
        return match[0]
    return "[address]"


def redact_text(value):
    value = value.replace(str(ROOT) + "/", "").replace(str(ROOT), ".")
    for name in MACHINE_NAMES:
        value = re.sub(r"(?<![\w-])" + re.escape(name) + r"(?![\w-])",
                       "[local]", value, flags=re.IGNORECASE)
    value = CREDENTIAL.sub("[credential]", value)
    value = CREDENTIAL_URL.sub(r"\1", value)
    value = IP_ADDRESS.sub(_hide_ip, value)
    # Repository and paper URLs use public DNS names; preserve those references.
    urls = []
    def retain_url(match):
        urls.append(match[0])
        return "\x01" + str(len(urls) - 1) + "\x02"
    value = PUBLIC_URL.sub(retain_url, value)
    value = ABSOLUTE.sub("[path]", value)
    return re.sub(r"\x01(\d+)\x02", lambda match: urls[int(match[1])], value)


def portable(value):
    if isinstance(value, dict):
        return {redact_text(k) if isinstance(k, str) else k: portable(item)
                for k, item in value.items()
                if re.sub(r"[^a-z]", "", str(k).lower()) not in PRIVATE_KEYS}
    if isinstance(value, (list, tuple)):
        return [portable(item) for item in value]
    return redact_text(value) if isinstance(value, str) else value

"""
Minimal reader and checker for Open Knowledge Format (OKF) v0.2 bundles.

Spec: https://github.com/GoogleCloudPlatform/open-knowledge-format (SPEC.md)

A bundle is a folder of markdown files. Each concept file starts with a YAML
frontmatter block (only `type` is required), followed by a markdown body.
`index.md` and `log.md` are reserved (listings and history, not concepts).
"""
import re
from dataclasses import dataclass, field
from pathlib import Path

import yaml

RESERVED = {"index.md", "log.md"}
_DELIM = "---"
_LINK = re.compile(r"\[[^\]]*\]\(([^)\s]+\.md)\)")
_DATE_HEADING = re.compile(r"^## (\S+)\s*$", re.M)


class _Loader(yaml.SafeLoader):
    """Keeps timestamps as the text the author wrote (YAML 1.2 behaviour),
    the same choice Google's reference implementation makes."""


_Loader.yaml_implicit_resolvers = {
    ch: [(tag, rx) for tag, rx in resolvers if tag != "tag:yaml.org,2002:timestamp"]
    for ch, resolvers in yaml.SafeLoader.yaml_implicit_resolvers.items()
}


@dataclass
class Concept:
    concept_id: str                  # path inside the bundle without ".md", e.g. "risk/high"
    frontmatter: dict = field(default_factory=dict)
    body: str = ""

    @property
    def type(self):
        return self.frontmatter.get("type")

    def section(self, heading):
        """Text under a top-level '# heading' in the body ('' if absent)."""
        match = re.search(rf"^# {re.escape(heading)}\s*$(.*?)(?=^# |\Z)", self.body, re.M | re.S)
        return match.group(1).strip() if match else ""

    def links(self):
        return _LINK.findall(self.body)


def split_frontmatter(text):
    """Returns (frontmatter_dict_or_None, body)."""
    lines = text.splitlines()
    if not lines or lines[0].strip() != _DELIM:
        return None, text
    for i in range(1, len(lines)):
        if lines[i].strip() == _DELIM:
            data = yaml.load("\n".join(lines[1:i]), Loader=_Loader) or {}
            if not isinstance(data, dict):
                raise ValueError("frontmatter is not a mapping")
            return data, "\n".join(lines[i + 1:]).strip()
    raise ValueError("frontmatter block is not closed with '---'")


def load_bundle(root):
    """Reads every concept in the bundle. Returns {concept_id: Concept}."""
    root = Path(root)
    concepts = {}
    for path in sorted(root.rglob("*.md")):
        if path.name in RESERVED:
            continue
        frontmatter, body = split_frontmatter(path.read_text(encoding="utf-8"))
        concept_id = path.relative_to(root).with_suffix("").as_posix()
        concepts[concept_id] = Concept(concept_id, frontmatter or {}, body)
    return concepts


def validate_bundle(root):
    """Checks OKF v0.2 conformance (spec section 11) plus link targets.

    Returns (errors, warnings). Errors break conformance; warnings are soft
    guidance (the spec says consumers must tolerate broken links)."""
    root = Path(root)
    errors, warnings = [], []
    for path in sorted(root.rglob("*.md")):
        rel = path.relative_to(root).as_posix()
        text = path.read_text(encoding="utf-8")
        try:
            frontmatter, body = split_frontmatter(text)
        except (ValueError, yaml.YAMLError) as exc:
            errors.append(f"{rel}: unparseable frontmatter ({exc})")
            continue

        if path.name == "index.md":
            if frontmatter is not None and (rel != "index.md" or set(frontmatter) - {"okf_version"}):
                errors.append(f"{rel}: index files may only carry frontmatter at the bundle root (okf_version)")
        elif path.name == "log.md":
            for heading in _DATE_HEADING.findall(text):
                if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", heading):
                    errors.append(f"{rel}: log date heading '{heading}' is not YYYY-MM-DD")
        elif frontmatter is None:
            errors.append(f"{rel}: concept has no frontmatter")
        elif not str(frontmatter.get("type") or "").strip():
            errors.append(f"{rel}: frontmatter has no 'type'")

        for target in _LINK.findall(body if frontmatter is not None else text):
            if target.startswith(("http://", "https://")):
                continue
            resolved = (root / target.lstrip("/")) if target.startswith("/") else (path.parent / target)
            if not resolved.resolve().exists():
                warnings.append(f"{rel}: link to missing '{target}'")
    return errors, warnings


def trust_tier(concept):
    """OKF section 5.3: unverified / machine-confirmed / human-reviewed."""
    verified = concept.frontmatter.get("verified")
    if not verified:
        return "unverified"
    events = [verified] if isinstance(verified, dict) else verified
    if any(str(e.get("by", "")).startswith("human:") for e in events):
        return "human-reviewed"
    return "machine-confirmed"

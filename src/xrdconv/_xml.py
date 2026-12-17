"""Namespace-agnostic helpers over :mod:`xml.etree.ElementTree`."""

from __future__ import annotations

import xml.etree.ElementTree as ET
from typing import Iterator, List, Optional


def local(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def parse(data: bytes) -> ET.Element:
    return ET.fromstring(data)


def iter_local(el: ET.Element, name: str) -> Iterator[ET.Element]:
    for e in el.iter():
        if local(e.tag) == name:
            yield e


def find_local(el: ET.Element, name: str) -> Optional[ET.Element]:
    return next(iter_local(el, name), None)


def children(el: ET.Element, name: str) -> List[ET.Element]:
    return [c for c in el if local(c.tag) == name]


def child(el: ET.Element, name: str) -> Optional[ET.Element]:
    for c in el:
        if local(c.tag) == name:
            return c
    return None


def text_of(el: Optional[ET.Element], default: str = "") -> str:
    if el is None or el.text is None:
        return default
    return el.text.strip()


def float_of(el: Optional[ET.Element], default=None):
    t = text_of(el)
    try:
        return float(t)
    except ValueError:
        return default


def to_bytes(root: ET.Element) -> bytes:
    _indent(root)
    return b'<?xml version="1.0" encoding="UTF-8"?>\n' + ET.tostring(root, encoding="utf-8")


def _indent(el: ET.Element, level: int = 0) -> None:
    pad = "\n" + "  " * level
    if len(el):
        if not el.text or not el.text.strip():
            el.text = pad + "  "
        for c in el:
            _indent(c, level + 1)
        if not c.tail or not c.tail.strip():  # noqa: B023 - last child
            c.tail = pad
    if level and (not el.tail or not el.tail.strip()):
        el.tail = pad

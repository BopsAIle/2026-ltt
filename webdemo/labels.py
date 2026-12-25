"""Nhãn người đọc được cho node, và tìm kiếm node theo tên hoặc id."""
from __future__ import annotations

from webdemo.bundle import KGBundle


class NodeLabels:
    """Tên hiển thị, loại node và tìm kiếm, dựng sẵn một lần cho cả dataset."""

    def __init__(self, bundle: KGBundle):
        self.bundle = bundle
        self._display: list[str] = []
        self._types: list[str] = []
        for entity_id in bundle.entity_ids:
            entry = bundle.raw_names.get(entity_id) or {}
            name = (entry.get("name") or "").strip()
            self._display.append(name if name else entity_id)
            node_type = (entry.get("type") or "").strip()
            self._types.append(node_type if node_type else "unknown")
        self._haystack = [
            f"{d}\n{e}".lower() for d, e in zip(self._display, bundle.entity_ids)
        ]

    def display(self, i: int) -> str:
        return self._display[i]

    def node_type(self, i: int) -> str:
        return self._types[i]

    def search(self, query: str, limit: int = 20) -> list[int]:
        """Chỉ số các node mà tên hiển thị hoặc entity id chứa `query`."""
        q = query.strip().lower()
        out: list[int] = []
        for i, hay in enumerate(self._haystack):
            if q in hay:
                out.append(i)
                if len(out) >= limit:
                    break
        return out

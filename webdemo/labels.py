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
        self._display_lower = [d.lower() for d in self._display]
        self._entity_lower = [e.lower() for e in bundle.entity_ids]

    def display(self, i: int) -> str:
        return self._display[i]

    def node_type(self, i: int) -> str:
        return self._types[i]

    def search(self, query: str, limit: int = 20) -> list[int]:
        """Chỉ số các node mà tên hiển thị hoặc entity id chứa `query`.

        Khớp chính xác đứng trước khớp đầu chuỗi, rồi mới tới khớp chứa. Thiếu
        thứ tự này thì gõ đúng một entity id vẫn có thể ra node khác chỉ vì id
        của nó *chứa* chuỗi đó (`"4959"` → `"14959"`).
        """
        q = query.strip().lower()
        if not q:
            return list(range(min(limit, self.bundle.num_nodes)))

        scored: list[tuple[int, int]] = []
        for i, (eid, name) in enumerate(
            zip(self._entity_lower, self._display_lower)
        ):
            if q == eid or q == name:
                tier = 0
            elif eid.startswith(q) or name.startswith(q):
                tier = 1
            elif q in eid or q in name:
                tier = 2
            else:
                continue
            scored.append((tier, i))
            if tier == 0 and len(scored) >= limit:
                break
        scored.sort()
        return [i for _, i in scored[:limit]]

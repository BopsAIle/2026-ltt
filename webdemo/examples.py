"""Truy vấn mẫu bấm-là-chạy, lấy từ chính dữ liệu train của mỗi dataset.

`head_id` là entity id thô chứ không phải chỉ số, vì chỉ số phụ thuộc thứ tự
nạp file; API đổi sang chỉ số khi phục vụ.
"""
from __future__ import annotations

EXAMPLES: dict[str, list[dict]] = {
    "kegg50k": [
        {
            "label": "Topiramate nhắm tới gene nào?",
            "head_id": "D00537",
            "relation": "DRUG_TARGET_GENE",
            "side": 1,
        },
        {
            "label": "Gene nào liên quan viêm võng mạc sắc tố?",
            "head_id": "H00527",
            "relation": "DISEASE_GENE",
            "side": 1,
        },
    ],
    "hetionet_aligned": [
        {
            "label": "Doxorubicin điều trị bệnh nào?",
            "head_id": "Compound::DB00997",
            "relation": "CtD",
            "side": 1,
        },
        {
            "label": "Temsirolimus làm giảm biểu hiện gene nào?",
            "head_id": "Compound::DB06287",
            "relation": "CdG",
            "side": 1,
        },
        {
            "label": "Gene nào liên quan ung thư máu?",
            "head_id": "Disease::DOID:2531",
            "relation": "DaG",
            "side": 1,
        },
    ],
    "suppkg_v1": [
        {
            "label": "Curcumin điều trị gì?",
            "head_id": "DC0010467",
            "relation": "TREATS",
            "side": 1,
        },
        {
            "label": "Vitamin D ảnh hưởng tới gì?",
            "head_id": "C0042866",
            "relation": "AFFECTS",
            "side": 1,
        },
        {
            "label": "Melatonin ảnh hưởng tới gì?",
            "head_id": "DC0025219",
            "relation": "AFFECTS",
            "side": 1,
        },
    ],
    "primekg": [
        {
            "label": "Dexamethasone được chỉ định cho bệnh nào?",
            "head_id": "14320",
            "relation": "indication",
            "side": 1,
        },
        {
            "label": "SOD2 liên quan bệnh nào?",
            "head_id": "4959",
            "relation": "disease_protein",
            "side": 0,
        },
    ],
}

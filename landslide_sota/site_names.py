"""Translate the original archive IDs at the publication boundary."""

CORE_SITE_LABELS = {
    "DaWanQi_Dataset": "DWQ",
    "HeiShan_Dataset": "HS",
    "LiuHuLiang_Dataset": "LHL",
    "HongYa_Dataset": "HY",
    "QiKe_Dataset": "QK",
    "JinBao_Dataset": "JB",
    "ZhuoDa_Dataset": "ZD",
    "YangChang_Dataset": "YC",
}
LEGACY_TO_PAPER = CORE_SITE_LABELS | {"YangChang1_Dataset": "YA", "MaErKang_Dataset": "MRK"}
PAPER_TO_LEGACY = {label: site for site, label in LEGACY_TO_PAPER.items()}


def translate_site_names(value, labels=LEGACY_TO_PAPER):
    """Translate exact IDs in report records, leaving scores and other text intact."""
    if isinstance(value, dict):
        translated = {}
        for key, item in value.items():
            target = labels.get(key, key)
            if target in translated:
                raise ValueError(f"Duplicate site key after translation: {target}")
            translated[target] = translate_site_names(item, labels)
        return translated
    if isinstance(value, list):
        return [translate_site_names(item, labels) for item in value]
    if isinstance(value, tuple):
        return tuple(translate_site_names(item, labels) for item in value)
    if isinstance(value, str):
        return labels.get(value, value)
    return value

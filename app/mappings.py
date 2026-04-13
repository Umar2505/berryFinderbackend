from dataclasses import dataclass
from typing import Dict, List


ANNUAL_CROP = "AnnualCrop"
FOREST = "Forest"
HERBACEOUS_VEGETATION = "HerbaceousVegetation"
HIGHWAY = "Highway"
INDUSTRIAL = "Industrial"
PASTURE = "Pasture"
PERMANENT_CROP = "PermanentCrop"
RESIDENTIAL = "Residential"
RIVER = "River"
SEA_LAKE = "SeaLake"


@dataclass(frozen=True)
class BerryInfo:
    name: str
    emoji: str
    color_hex: str


BERRY_CATALOG: Dict[str, BerryInfo] = {
    "Blueberry": BerryInfo(name="Blueberry", emoji="🫐", color_hex="#2F4B9B"),
    "Raspberry": BerryInfo(name="Raspberry", emoji="🍇", color_hex="#B33951"),
    "Bilberry": BerryInfo(name="Bilberry", emoji="🫐", color_hex="#3A4A9F"),
    "Gooseberry": BerryInfo(name="Gooseberry", emoji="🟢", color_hex="#4F8A3B"),
    "Blackcurrant": BerryInfo(name="Blackcurrant", emoji="🍒", color_hex="#4B2E83"),
    "Cloudberry": BerryInfo(name="Cloudberry", emoji="🟡", color_hex="#F4B400"),
    "Wild Strawberry": BerryInfo(name="Wild Strawberry", emoji="🍓", color_hex="#E63946"),
    "Cranberry": BerryInfo(name="Cranberry", emoji="🔴", color_hex="#B80F2A"),
    "Elderberry": BerryInfo(name="Elderberry", emoji="🟣", color_hex="#5A3D8E"),
    "Blackberry": BerryInfo(name="Blackberry", emoji="⚫", color_hex="#2B1B3F"),
    "Sea Buckthorn": BerryInfo(name="Sea Buckthorn", emoji="🟠", color_hex="#E77C22"),
    "Juniper Berry": BerryInfo(name="Juniper Berry", emoji="🔵", color_hex="#355C7D"),
    "No Berry": BerryInfo(name="No Berry", emoji="⭕", color_hex="#808080"),
    "Crowberry": BerryInfo(name="Crowberry", emoji="🔴", color_hex="#7A0019"),
}


LAND_COVER_RULES = {
    ANNUAL_CROP: {
        "soil": "Cultivated / Loamy",
        "berries": ["Wild Strawberry", "Blackberry"],
    },
    FOREST: {
        "soil": "Acidic / Humus-rich",
        "berries": ["Blueberry", "Raspberry"],
    },
    HERBACEOUS_VEGETATION: {
        "soil": "Sandy / Mixed Grassland",
        "berries": ["Wild Strawberry", "Gooseberry"],
    },
    HIGHWAY: {
        "soil": "Disturbed Verge Soil",
        "berries": ["Blackberry", "Elderberry"],
    },
    INDUSTRIAL: {
        "soil": "Compacted / Low Organic",
        "berries": ["Blackberry", "Elderberry"],
    },
    PASTURE: {
        "soil": "Neutral Grazing Soil",
        "berries": ["Wild Strawberry", "Gooseberry"],
    },
    PERMANENT_CROP: {
        "soil": "Managed Orchard / Vineyard Soil",
        "berries": ["Blackcurrant", "Raspberry"],
    },
    RESIDENTIAL: {
        "soil": "Urban Garden Soil",
        "berries": ["Blackcurrant", "Gooseberry"],
    },
    RIVER: {
        "soil": "Alluvial / Moist",
        "berries": ["Cranberry", "Cloudberry"],
    },
    SEA_LAKE: {
        "soil": "Wetland Edge / Saline-Influenced",
        "berries": ["Sea Buckthorn", "Crowberry"],
    },
}


DEFAULT_CLASS_NAMES: List[str] = list(LAND_COVER_RULES.keys())


CLASS_ALIASES = {
    "annualcrop": ANNUAL_CROP,
    "annual crop": ANNUAL_CROP,
    "forest": FOREST,
    "herbaceousvegetation": HERBACEOUS_VEGETATION,
    "herbaceous vegetation": HERBACEOUS_VEGETATION,
    "highway": HIGHWAY,
    "industrial": INDUSTRIAL,
    "pasture": PASTURE,
    "permanentcrop": PERMANENT_CROP,
    "permanent crop": PERMANENT_CROP,
    "residential": RESIDENTIAL,
    "river": RIVER,
    "sea lake": SEA_LAKE,
    "sealake": SEA_LAKE,
}


def normalize_land_cover_name(raw_name: str) -> str:
    candidate = raw_name.strip().lower().replace("_", " ")
    if candidate in CLASS_ALIASES:
        return CLASS_ALIASES[candidate]

    for key, mapped in CLASS_ALIASES.items():
        if key in candidate:
            return mapped

    return FOREST

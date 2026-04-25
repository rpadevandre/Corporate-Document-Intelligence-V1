from dataclasses import dataclass


@dataclass
class ThemeConfig:
    primary_color_hex: str = "4B3F99"
    secondary_color_hex: str = "6E5CCF"
    accent_color_hex: str = "2C7BE5"
    text_dark_hex: str = "000000"
    text_light_hex: str = "FFFFFF"


@dataclass
class AppConfig:
    chunk_size: int = 700
    chunk_overlap: int = 100

from dataclasses import dataclass


@dataclass
class CorporateTheme:
    primary_color_hex: str = "4B3F99"
    secondary_color_hex: str = "6E5CCF"
    text_dark_hex: str = "000000"
    text_light_hex: str = "FFFFFF"

    def preferred_text_for_background(self, background_hex: str) -> str:
        bg = background_hex.lstrip("#")
        if len(bg) != 6:
            return self.text_dark_hex
        r = int(bg[0:2], 16)
        g = int(bg[2:4], 16)
        b = int(bg[4:6], 16)
        luminance = (0.2126 * r + 0.7152 * g + 0.0722 * b) / 255
        return self.text_dark_hex if luminance > 0.5 else self.text_light_hex

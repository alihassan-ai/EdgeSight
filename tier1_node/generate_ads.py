#!/usr/bin/env python3
"""Generate placeholder ad creatives."""
from PIL import Image, ImageDraw, ImageFont
from pathlib import Path

W, H = 1920, 1080

ads = [
    {"id": "coffee", "text": "BREW CAFÉ\nFreshly Roasted", "bg": (101, 67, 33), "fg": (255, 230, 180)},
    {"id": "phone", "text": "ZETA MOBILE\n5G Unlimited", "bg": (0, 102, 204), "fg": (255, 255, 255)},
    {"id": "sneaker", "text": "DASH KICKS\n50% OFF Flash Sale", "bg": (220, 20, 60), "fg": (255, 255, 255)},
    {"id": "food", "text": "QUICKBITE\nDeliver in 15 min", "bg": (34, 139, 34), "fg": (255, 255, 255)},
]

out = Path("assets/ads")
out.mkdir(parents=True, exist_ok=True)

for ad in ads:
    img = Image.new("RGB", (W, H), ad["bg"])
    draw = ImageDraw.Draw(img)
    try:
        font = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 120)
    except:
        font = ImageFont.load_default()
    bbox = draw.textbbox((0, 0), ad["text"], font=font)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    x, y = (W - tw) // 2, (H - th) // 2 - 50
    draw.text((x, y), ad["text"], fill=ad["fg"], font=font, align="center")
    img.save(out / f"{ad['id']}.png")
    print(f"Created {ad['id']}.png")

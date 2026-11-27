#!/usr/bin/env python3
"""Regenerates Fixtures/sample-page.png: a synthetic manga page, no third-party art.

Requires Pillow and a Japanese system font (Hiragino on macOS).
"""
from PIL import Image, ImageDraw, ImageFont

W, H = 1000, 1400
FONT = "/System/Library/Fonts/ヒラギノ角ゴシック W3.ttc"
image = Image.new("RGB", (W, H), "white")
draw = ImageDraw.Draw(image)
font = ImageFont.truetype(FONT, 40)


def bubble(box, radius=48, width=5):
    draw.rounded_rectangle(box, radius=radius, outline="black", width=width, fill="white")


def vertical(text, x, top, size=40):
    face = ImageFont.truetype(FONT, size)
    for index, char in enumerate(text):
        draw.text((x, top + index * (size + 6)), char, font=face, fill="black", anchor="mm")


def horizontal(text, x, y, size=34):
    face = ImageFont.truetype(FONT, size)
    draw.text((x, y), text, font=face, fill="black", anchor="mm")


# Right bubble: two vertical columns, right column read first.
bubble((520, 120, 930, 620))
vertical("これは", 860, 250)
vertical("テストです", 740, 330)

# Left bubble: horizontal lettering.
bubble((80, 820, 480, 1080))
horizontal("マンガの翻訳", 280, 950)

# Free text / narration at the bottom.
horizontal("サンプルページ", 500, 1260, size=28)

image.save("Fixtures/sample-page.png")
print("wrote Fixtures/sample-page.png", image.size)

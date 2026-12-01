"""Draws the app icon at 1024 px and saves .ico + tray PNGs (live = blue accent, off = grey)."""
import os

from PIL import Image, ImageDraw, ImageFilter

APP = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(APP, "assets")
S = 1024


def squircle_mask(size, n=5.0):
    """Apple-style superellipse mask."""
    m = Image.new("L", (size, size), 0)
    px = m.load()
    r = size / 2
    for y in range(size):
        dy = abs((y + 0.5 - r) / r)
        for x in range(size):
            dx = abs((x + 0.5 - r) / r)
            if dx ** n + dy ** n <= 1:
                px[x, y] = 255
    return m


def draw(accent):
    big = S * 2                                  # supersample for smooth edges
    img = Image.new("RGBA", (big, big), (0, 0, 0, 0))
    # background: near-black with a faint top light, no colour gradients
    bg = Image.new("RGBA", (big, big), (16, 16, 19, 255))
    light = Image.new("L", (big, big), 0)
    ImageDraw.Draw(light).ellipse((-big * 0.2, -big * 0.9, big * 1.2, big * 0.45), fill=34)
    light = light.filter(ImageFilter.GaussianBlur(big * 0.08))
    bg.paste((255, 255, 255, 255), (0, 0), light)
    mask = squircle_mask(big)
    img.paste(bg, (0, 0), mask)
    d = ImageDraw.Draw(img)
    # rim highlight
    rim = Image.new("L", (big, big), 0)
    ImageDraw.Draw(rim).rounded_rectangle((6, 6, big - 6, big - 6), radius=big * 0.23, outline=60, width=6)
    img.paste((255, 255, 255, 255), (0, 0), Image.composite(rim, Image.new("L", (big, big), 0), mask))

    cx, cy = big * 0.41, big * 0.47
    w, h = big * 0.17, big * 0.34
    white = (245, 245, 247, 255)
    # mic capsule
    d.rounded_rectangle((cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2), radius=w / 2, fill=white)
    # cradle
    lw = int(big * 0.034)
    cr = w * 0.95
    d.arc((cx - cr, cy - h * 0.05, cx + cr, cy + h * 0.5 + cr * 0.55), 0, 180, fill=white, width=lw)
    stem_top = cy + h * 0.5 + cr * 0.3
    d.line((cx, stem_top, cx, stem_top + big * 0.075), fill=white, width=lw)
    d.rounded_rectangle((cx - big * 0.085, stem_top + big * 0.07, cx + big * 0.085, stem_top + big * 0.07 + lw),
                        radius=lw / 2, fill=white)
    # voice arcs: your voice going out transformed
    for i, rad in enumerate((0.235, 0.32, 0.405)):
        rr = big * rad
        a = 255 - i * 55
        d.arc((cx - rr, cy - rr, cx + rr, cy + rr), -38, 38, fill=accent + (a,), width=int(big * 0.032))
    return img.resize((S, S), Image.LANCZOS)


def main():
    os.makedirs(OUT, exist_ok=True)
    live = draw((0, 122, 255))
    off = draw((142, 142, 147))
    live.save(os.path.join(OUT, "voice_changer.ico"), sizes=[(16, 16), (24, 24), (32, 32), (48, 48),
                                                             (64, 64), (128, 128), (256, 256)])
    live.resize((256, 256), Image.LANCZOS).save(os.path.join(OUT, "icon_live.png"))
    off.resize((256, 256), Image.LANCZOS).save(os.path.join(OUT, "icon_off.png"))
    preview = Image.new("RGBA", (256 * 2 + 48 + 64 + 32, 256 + 32), (40, 40, 44, 255))
    preview.paste(live.resize((256, 256), Image.LANCZOS), (16, 16), live.resize((256, 256), Image.LANCZOS))
    preview.paste(off.resize((256, 256), Image.LANCZOS), (288, 16), off.resize((256, 256), Image.LANCZOS))
    small = live.resize((32, 32), Image.LANCZOS)
    preview.paste(small, (560, 16), small)
    tiny = live.resize((16, 16), Image.LANCZOS)
    preview.paste(tiny, (568, 64), tiny)
    preview.save(os.path.join(OUT, "icon_preview.png"))
    print("icons written")


if __name__ == "__main__":
    main()

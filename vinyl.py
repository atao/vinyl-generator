#!/usr/bin/env python3
"""Animate a spinning vinyl record from a square cover and an optional label image.

Usage: uv run vinyl.py cover.jpg [label.png] [--audio track.mp3] [-o mp4 gif ...]
Requires Pillow, numpy and ffmpeg.
"""
import argparse, datetime, functools, os, subprocess, tempfile, wave
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
from PIL import Image, ImageColor, ImageDraw, ImageFilter, ImageFont, ImageOps

CX, CY, R, RL = 963.25, 966.5, 655.0, 265.5   # disc centre, disc radius, label radius
SPINDLE = (963.6, 966.0, 38.5)                # centre and radius of the spindle ring
HOLE = 26.0                                   # radius of the spindle hole
SCENE_SIZE, DISC_SIZE = (3008, 1508), (1923, 1924)
DISC_XY, SLEEVE_XY, SLEEVE = (900, -262), (393, 35), 1332
CROP = (330, 0, 2630, 1508)                   # useful area of the scene, without margins
FORMATS = {'original': (1504, 754),           # 2:1
           'square': (1080, 1080),            # Instagram / Facebook post
           'portrait': (1080, 1350),          # Instagram feed 4:5
           'vertical': (1080, 1920),          # Stories, Reels, TikTok, Shorts
           'landscape': (1920, 1080),         # YouTube 16:9
           'link': (1200, 628)}               # Facebook / LinkedIn / X wide
SPEEDS = {'33': 1.8, '45': 4 / 3}             # seconds per revolution
OUTPUTS = ('mp4', 'webm', 'gif', 'png')
MAX_DURATION = 900
YEAR = datetime.date.today().year
RING_TEXTS = {'top': 'HIGH FIDELITY STEREO', 'bottom': f'℗ & © {YEAR} · ALL RIGHTS RESERVED',
              'left': 'SIDE A', 'right': '33⅓ RPM'}
PLACEMENTS = ('above', 'below', 'cover_top', 'cover_bottom', 'label')


def open_image(path):
    return ImageOps.exif_transpose(Image.open(path)).convert('RGBA')


def round_mask(size, cx, cy, r):
    """Anti-aliased circular mask."""
    s = 4
    m = Image.new('L', (size[0] * s, size[1] * s), 0)
    ImageDraw.Draw(m).ellipse([(cx + .5 - r) * s, (cy + .5 - r) * s,
                               (cx + .5 + r) * s, (cy + .5 + r) * s], fill=255)
    return m.resize(size, Image.LANCZOS)


def load_font(path, size):
    """Load a font file, or Pillow's built-in font when none is installed."""
    if path is None:
        return ImageFont.load_default(size)
    try:
        return ImageFont.truetype(str(path), size)
    except OSError:
        raise ValueError('The font cannot be read.')


def installed_fonts():
    """Fonts found with fontconfig: {display name: file}."""
    try:
        r = subprocess.run(['fc-list', '--format', '%{family[0]}\t%{style[0]}\t%{file}\n'],
                           capture_output=True, text=True)
    except FileNotFoundError:
        return {}
    found = {}
    for line in r.stdout.splitlines():
        family, style, file = line.split('\t')
        if file.lower().endswith(('.ttf', '.otf')):
            found[f'{family} — {style}'] = file
    return dict(sorted(found.items()))


def default_font():
    fonts = installed_fonts()
    for name in ('DejaVu Sans — Bold', 'Liberation Sans — Bold', 'Ubuntu — Bold'):
        if name in fonts:
            return fonts[name]
    return None


class Text:
    """Title and subtitle written on the picture."""

    def __init__(self, title='', subtitle='', font=None, color='#222222',
                 size=1.0, placements=(), outline=False):
        self.lines = [(t.strip(), s) for t, s in ((title, 1.0), (subtitle, .55)) if t.strip()]
        self.font = font or default_font()
        self.color = ImageColor.getrgb(color)
        self.size = size
        self.placements = set(placements) if self.lines else set()
        self.outline = outline
        if self.placements:
            load_font(self.font, 20)

    def line_image(self, line, scale, base, max_width):
        """Transparent image of one line, shrunk if it is too wide."""
        points = max(8, round(base * scale * self.size))
        while True:
            font = load_font(self.font, points)
            stroke = max(1, points // 18) if self.outline else 0
            left, top, right, bottom = font.getbbox(line, stroke_width=stroke)
            if right - left <= max_width or points <= 8:
                break
            points = max(8, int(points * max_width / (right - left)))
        r, g, b = self.color[:3]
        contrast = (0, 0, 0) if .3 * r + .6 * g + .1 * b > 140 else (255, 255, 255)
        image = Image.new('RGBA', (max(1, int(right - left)) + 4, max(1, int(bottom - top)) + 4))
        ImageDraw.Draw(image).text((2 - left, 2 - top), line, font=font, fill=self.color,
                                   stroke_width=stroke, stroke_fill=contrast)
        return image

    def stack(self, base, max_width):
        """Title and subtitle stacked and centred."""
        parts = [self.line_image(t, s, base, max_width) for t, s in self.lines]
        gap = round(base * .35 * self.size)
        image = Image.new('RGBA', (max(p.width for p in parts),
                                   sum(p.height for p in parts) + gap * (len(parts) - 1)))
        y = 0
        for p in parts:
            image.alpha_composite(p, ((image.width - p.width) // 2, y))
            y += p.height + gap
        return image


def bilinear(img, x, y):
    x = np.clip(x, 0, img.shape[1] - 1.001); y = np.clip(y, 0, img.shape[0] - 1.001)
    x0 = x.astype(int); y0 = y.astype(int)
    fx = (x - x0)[..., None]; fy = (y - y0)[..., None]
    return (img[y0, x0] * (1 - fx) * (1 - fy) + img[y0, x0 + 1] * fx * (1 - fy)
            + img[y0 + 1, x0] * (1 - fx) * fy + img[y0 + 1, x0 + 1] * fx * fy)


def reflections(rgb):
    """The part of the disc that stays still: light, smoothed along the angle."""
    na, nr = 1440, int(R) + 3
    theta = np.arange(na) * 2 * np.pi / na
    r = np.arange(nr)[:, None]
    polar = bilinear(rgb, CX + r * np.cos(theta), CY + r * np.sin(theta))
    g = np.exp(-2 * (np.pi * np.fft.fftfreq(na) * 7 * na / 360) ** 2)
    smooth = np.real(np.fft.ifft(np.fft.fft(polar, axis=1) * g[None, :, None], axis=1))
    smooth = np.concatenate([smooth, smooth[:, :1]], axis=1)
    yy, xx = np.mgrid[0:rgb.shape[0], 0:rgb.shape[1]].astype(np.float32)
    radius = np.hypot(xx - CX, yy - CY)
    angle = (np.arctan2(yy - CY, xx - CX) % (2 * np.pi)) * na / (2 * np.pi)
    grooves = np.clip((radius - RL - 2) / 4, 0, 1) * np.clip((R - 8 - radius) / 4, 0, 1)
    return (bilinear(smooth, angle, np.minimum(radius, nr - 2)) * grooves[..., None]).astype(np.float32)


def ring_label(picture, texts, font_path, band='#111111', color='#e8c56a'):
    """Shrink the picture and surround it with curved text, like a record label."""
    side, radius = 1062, 531
    inner = int(radius * .78)
    image = Image.new('RGBA', (side, side), ImageColor.getrgb(band))
    photo = ImageOps.fit(picture, (inner * 2, inner * 2), Image.LANCZOS)
    mask = round_mask(photo.size, inner - .5, inner - .5, inner)
    image.paste(photo, (radius - inner, radius - inner),
                Image.fromarray(np.minimum(np.array(mask), np.array(photo)[..., 3])))
    draw = ImageDraw.Draw(image)
    for r, w in ((inner + 6, 4), (radius - 12, 3)):
        draw.ellipse([radius - r, radius - r, radius + r, radius + r], outline=color, width=w)

    middle = (inner + radius) / 2 - 3
    # central angle, widest span (degrees), reading direction
    places = {'top': (-90, 112, 1), 'bottom': (90, 112, -1), 'left': (180, 52, 1), 'right': (0, 52, 1)}
    for place, (centre, span, way) in places.items():
        words = texts.get(place, '').strip()
        if not words:
            continue
        points = 52
        while True:
            font = load_font(font_path, points)
            advances = [font.getlength(c) + points * .06 for c in words]
            total = np.degrees(sum(advances) / middle)
            if total <= span or points <= 14:
                break
            points -= 2
        position = centre - way * total / 2
        for letter, advance in zip(words, advances):
            step = np.degrees(advance / middle)
            a = position + way * step / 2
            position += way * step
            cell = Image.new('RGBA', (points * 3, points * 3))
            ImageDraw.Draw(cell).text((points * 1.5, points * 1.5), letter, font=font,
                                      fill=color, anchor='mm')
            cell = cell.rotate(-(a + 90 * way), resample=Image.BICUBIC)
            x = radius + middle * np.cos(np.radians(a)) - cell.width / 2
            y = radius + middle * np.sin(np.radians(a)) - cell.height / 2
            image.alpha_composite(cell, (round(x), round(y)))
    return image


def block_label(picture, blocks, font_path, speed='33', blur=False):
    """Write text blocks around the spindle hole, as on a real record.

    blocks: title, artist, side, reference, tracks (several lines).
    The picture is darkened so that white text stays readable.
    """
    side, radius = 1062, 531
    picture = ImageOps.fit(picture, (side, side), Image.LANCZOS)
    if blur:                                  # hides lettering already on the picture
        picture = picture.filter(ImageFilter.GaussianBlur(22))
    label = Image.new('RGBA', picture.size, (0, 0, 0, 255))
    label.alpha_composite(picture)
    label.alpha_composite(Image.new('RGBA', picture.size, (0, 0, 0, 125)))
    draw = ImageDraw.Draw(label)

    def write(words, x, y, points, width, color='white'):
        words = words.strip()
        if not words:
            return
        font = load_font(font_path, points)
        length = font.getlength(words)
        if length > width:
            font = load_font(font_path, max(12, int(points * width / length)))
        draw.text((x, y), words, font=font, fill=color, anchor='mm',
                  stroke_width=2, stroke_fill=(0, 0, 0))

    gold = '#f0cf7a'
    # top: title and artist
    write(blocks.get('title', '').upper(), radius, 240, 84, 720)
    write(blocks.get('artist', ''), radius, 335, 52, 640, gold)
    draw.line([(300, 390), (762, 390)], fill=gold, width=3)
    # beside the hole: side and stereo, reference and speed
    write(blocks.get('side', '').upper(), 220, 500, 52, 270)
    write('STEREO', 220, 562, 36, 270, gold)
    write(blocks.get('reference', '').upper(), 842, 500, 40, 270)
    write('33⅓ RPM' if speed == '33' else '45 RPM', 842, 562, 36, 270, gold)
    # bottom: track list or credits
    draw.line([(300, 672), (762, 672)], fill=gold, width=3)
    tracks = [t for t in blocks.get('tracks', '').splitlines() if t.strip()][:6]
    for rank, track in enumerate(tracks):
        y = 714 + rank * 44
        chord = 2 * np.sqrt(radius ** 2 - (y + 20 - radius) ** 2)
        write(track, radius, y, 34, chord - 90)
    write(f'℗ & © {YEAR}', radius, 995, 26, 300, gold)
    return label


@functools.lru_cache(maxsize=None)
def disc_art():
    """Draw the bare record: grooves, light reflections, label area and spindle."""
    w, h = DISC_SIZE
    rng = np.random.default_rng(33)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    radius = np.hypot(xx - CX, yy - CY)
    angle = np.arctan2(yy - CY, xx - CX)

    # grooves: brightness that varies from one radius to the next
    fine = np.convolve(rng.standard_normal(int(R) * 2), np.ones(3) / 3, 'same')
    grooves = np.interp(radius, np.arange(fine.size) * .75, fine)
    # two broad beams of light, which stay still while the record turns
    light = (np.maximum(0, np.cos(angle - np.radians(-42))) ** 10
             + .8 * np.maximum(0, np.cos(angle - np.radians(142))) ** 10
             + .22 * np.maximum(0, np.cos(angle - np.radians(30))) ** 24)
    shade = 6 + 52 * light + grooves * (3 + 16 * light)
    # smooth bands between tracks and around the label
    for centre, width in ((RL + 45, 38), (470, 5), (575, 4)):
        shade -= grooves * (3 + 16 * light) * .8 * np.clip(1 - np.abs(radius - centre) / width, 0, 1)
    # faint dust, so that the rotation shows
    specks = Image.fromarray(rng.standard_normal((h // 4, w // 4)).astype(np.float32))
    shade += np.array(specks.resize((w, h), Image.BICUBIC)) * (1 + 4 * light)
    shade += 55 * np.clip(1 - np.abs(radius - (R - 5)) / 3, 0, 1) * (.4 + .6 * light.clip(0, 1))
    rgb = np.repeat(np.clip(shade, 0, 255)[..., None], 3, axis=2)

    def paint(mask, color):
        nonlocal rgb
        m = np.clip(mask, 0, 1)[..., None]
        rgb = rgb * (1 - m) + np.array(color, np.float32) * m

    paint(RL + 6 - radius, (232, 158, 36))            # rim of the label
    paint(RL + .5 - radius, (128, 128, 128))          # replaced by the label picture
    # metal ring around the spindle hole
    ring = np.hypot(xx - SPINDLE[0], yy - SPINDLE[1])
    metal = 22 + 95 * np.maximum(0, np.cos(np.arctan2(yy - SPINDLE[1], xx - SPINDLE[0]) - 1.7)) ** 2
    m = np.clip(SPINDLE[2] - ring, 0, 1)[..., None]
    rgb = rgb * (1 - m) + metal[..., None] * m

    alpha = 255 * np.clip(R - radius, 0, 1) * np.clip(ring - HOLE, 0, 1)
    return Image.fromarray(np.dstack([rgb, alpha]).round().astype(np.uint8))


@functools.lru_cache(maxsize=None)
def bottom_shadow():
    """Soft shadow under the sleeve and the record."""
    alpha = Image.new('L', SCENE_SIZE, 0)
    ImageDraw.Draw(alpha).ellipse([450, 1345, 2510, 1420], fill=185)
    layer = Image.new('RGBA', SCENE_SIZE)
    layer.putalpha(alpha.filter(ImageFilter.GaussianBlur(28)))
    return layer


@functools.lru_cache(maxsize=None)
def sleeve_shadow():
    """Shadow cast by the sleeve on the record only."""
    right = SLEEVE_XY[0] + SLEEVE
    alpha = Image.new('L', SCENE_SIZE, 0)
    ImageDraw.Draw(alpha).rectangle([right - 120, 0, right + 40, SCENE_SIZE[1]], fill=190)
    alpha = np.array(alpha.filter(ImageFilter.GaussianBlur(30))).astype(np.float32)
    yy, xx = np.mgrid[0:SCENE_SIZE[1], 0:SCENE_SIZE[0]].astype(np.float32)
    radius = np.hypot(xx - DISC_XY[0] - CX, yy - DISC_XY[1] - CY)
    layer = Image.new('RGBA', SCENE_SIZE)
    layer.putalpha(Image.fromarray((alpha * np.clip(R - radius, 0, 1)).astype(np.uint8)))
    return layer


class Scene:
    def __init__(self, cover, label=None, text=None, ring=None, blocks=None, speed='33'):
        text = text or Text()
        disc = disc_art()
        d = np.array(disc).astype(np.float32)
        self.alpha = d[..., 3]
        self.still = reflections(d[..., :3])
        texture = d[..., :3] - self.still

        # the label spins with the disc; without a label image, the cover is used
        side = int(round(RL * 2)) + 2
        source = open_image(label or cover)
        if blocks is not None:
            source = block_label(source, blocks, text.font, speed, blur=not label)
        if ring:
            source = ring_label(source, ring, text.font,
                                ring.get('band', '#111111'), ring.get('color', '#e8c56a'))
        sticker = ImageOps.fit(source, (side, side), Image.LANCZOS)
        if 'label' in text.placements:
            # title above the hole, subtitle below
            for rank, (line, scale) in enumerate(text.lines):
                part = text.line_image(line, scale, RL * .26, int(RL * 1.45))
                y = side // 2 + int(RL * (-.5 if rank == 0 else .5)) - part.height // 2
                sticker.alpha_composite(part, ((side - part.width) // 2, max(0, y)))
        layer = Image.new('RGBA', disc.size)
        layer.paste(sticker, (int(round(CX - side / 2)), int(round(CY - side / 2))))
        a = np.array(layer).astype(np.float32)
        m = np.array(round_mask(disc.size, CX, CY, RL)).astype(np.float32) / 255
        m = (m * a[..., 3] / 255)[..., None]
        texture = texture * (1 - m) + a[..., :3] * m
        self.texture = [Image.fromarray(texture[..., i].astype(np.float32)) for i in range(3)]

        # the spindle ring and hole do not move
        self.spindle_mask = np.array(round_mask(disc.size, *SPINDLE)).astype(np.float32)[..., None] / 255
        self.spindle_rgb = d[..., :3]

        self.under = bottom_shadow()
        self.over = sleeve_shadow().copy()
        sleeve = ImageOps.fit(open_image(cover), (SLEEVE, SLEEVE), Image.LANCZOS)
        for place in ('cover_top', 'cover_bottom'):
            if place in text.placements:
                stack = text.stack(SLEEVE * .1, int(SLEEVE * .9))
                margin = int(SLEEVE * .06)
                y = margin if place == 'cover_top' else SLEEVE - margin - stack.height
                sleeve.alpha_composite(stack, ((SLEEVE - stack.width) // 2, max(0, y)))
        self.over.alpha_composite(sleeve, SLEEVE_XY)
        for channel in self.texture:
            channel.load()

    def image(self, degrees):
        rot = np.dstack([np.array(t.rotate(-degrees, resample=Image.BICUBIC,
                                           center=(CX + .5, CY + .5))) for t in self.texture])
        rgb = rot + self.still
        rgb = rgb * (1 - self.spindle_mask) + self.spindle_rgb * self.spindle_mask
        disc = Image.fromarray(np.dstack([np.clip(rgb, 0, 255), self.alpha]).round().astype(np.uint8))
        layer = Image.new('RGBA', self.under.size)
        layer.paste(disc, DISC_XY)
        scene = Image.alpha_composite(self.under, layer)
        scene.alpha_composite(self.over)
        return scene


class Frame:
    """Background and outside text, prepared once for every picture."""

    def __init__(self, format_, cover, background='blur', text=None):
        text = text or Text()
        width, height = self.size = FORMATS[format_]
        if background == 'blur':
            small = ImageOps.fit(open_image(cover).convert('RGB'), (width // 8, height // 8))
            soft = small.filter(ImageFilter.GaussianBlur(min(small.size) / 25))
            self.background = soft.resize(self.size, Image.BICUBIC).point(lambda v: int(v * .85)).convert('RGBA')
        else:
            try:
                color = (255, 255, 255) if background == 'white' else ImageColor.getrgb(background)[:3]
            except ValueError:
                raise ValueError('Invalid background colour.')
            self.background = Image.new('RGBA', self.size, color)

        base = min(width, height) * .075
        top = bottom = None
        if 'above' in text.placements:
            top = text.stack(base, int(width * .9))
        if 'below' in text.placements:
            bottom = text.stack(base, int(width * .9))

        self.full = format_ == 'original' and not (top or bottom)
        if self.full:                         # the whole scene, untouched
            self.scene_size, self.scene_xy = self.size, (0, 0)
            return
        margin = int(base * .6)
        used = sum(p.height + margin for p in (top, bottom) if p)
        free = max(height - used - (margin if used else 0), height // 4)
        w, h = CROP[2] - CROP[0], CROP[3] - CROP[1]
        scale = min(width / w, free / h)
        self.scene_size = (round(w * scale), round(h * scale))
        y = (height - self.scene_size[1] - used) // 2
        if top:
            self.background.alpha_composite(top, ((width - top.width) // 2, max(0, y)))
            y += top.height + margin
        self.scene_xy = ((width - self.scene_size[0]) // 2, max(0, y))
        y += self.scene_size[1] + margin
        if bottom:
            self.background.alpha_composite(bottom, ((width - bottom.width) // 2,
                                                     min(y, height - bottom.height)))

    def image(self, scene):
        if not self.full:
            scene = scene.crop(CROP)
        result = self.background.copy()
        result.alpha_composite(scene.resize(self.scene_size, Image.LANCZOS), self.scene_xy)
        return result.convert('RGB')


def ffmpeg(*args):
    subprocess.run(['ffmpeg', '-v', 'error', '-y', *map(str, args)], check=True)


def audio_duration(audio):
    r = subprocess.run(['ffprobe', '-v', 'error', '-protocol_whitelist', 'file', '-select_streams', 'a:0',
                        '-show_entries', 'stream=codec_type:format=duration', '-of', 'csv=p=0', str(audio)],
                       capture_output=True, text=True)
    fields = r.stdout.split()
    if r.returncode or 'audio' not in fields:
        raise ValueError('The audio file cannot be read.')
    return float(fields[-1])


def needle_drop(path, duration=2.8, rate=44100):
    """Synthesise the sound of a needle landing on a record.

    Contact and small bounce, hiss, platter rumble, crackles and a tick
    that comes back on every revolution.
    """
    rng = np.random.default_rng(45)
    n = int(duration * rate)
    t = np.arange(n) / rate
    contact = .12                                 # when the needle lands

    def band_noise(low, high, slope=0.0):
        """Band-limited noise with an RMS level of 1."""
        spectrum = np.fft.rfft(rng.standard_normal(n))
        f = np.fft.rfftfreq(n, 1 / rate) + 1e-6
        shape = 1 / (1 + (low / f) ** 4) / (1 + (f / high) ** 4) * (f / 1000) ** -slope
        x = np.fft.irfft(spectrum * shape, n)
        return x / x.std()

    def add(track, start, signal):
        i = int(start * rate)
        j = min(n, i + len(signal))
        if i < j:
            track[i:j] += signal[:j - i]

    def thump(strength, pitch):
        u = np.arange(int(.35 * rate)) / rate
        body = (np.sin(2 * np.pi * pitch * u) * np.exp(-u * 16)
                + .45 * np.sin(2 * np.pi * pitch * 2.7 * u) * np.exp(-u * 30))
        scrape = np.convolve(rng.standard_normal(len(u)), np.ones(8) / 8, 'same')
        return strength * (body * np.minimum(1, u * 700) + .8 * scrape * np.exp(-u * 55))

    def crackle(strength, width):
        """A short impulse that rings for an instant."""
        u = np.arange(int(width * 8) + 8)
        freq = rng.uniform(900, 6000)
        x = np.cos(2 * np.pi * freq * u / rate) * np.exp(-u / width)
        return strength * rng.choice((-1, 1)) * x

    shared = thump(.55, 58)
    channels = []
    after = np.clip((t - contact) / .08, 0, 1)    # silence before contact
    for _ in range(2):
        track = np.zeros(n)
        add(track, contact, shared)
        add(track, contact + .19, thump(.16, 80))             # bounce
        # hiss and rumble, swaying with the rotation
        sway = 1 + .25 * np.sin(2 * np.pi * (t - contact) / SPEEDS['33'])
        track += after * sway * (.007 * band_noise(300, 7000, .5) + .016 * band_noise(20, 90, 1))
        # many tiny grains, a few sharp crackles
        for start in rng.uniform(contact, duration, int(duration * 140)):
            add(track, start, crackle(.012 * rng.lognormal(0, .7), rng.uniform(2, 7)))
        for start in rng.uniform(contact + .25, duration, int(duration * 6)):
            add(track, start, crackle(rng.uniform(.07, .22), rng.uniform(5, 22)))
        channels.append(track)
    # the same scratch on every revolution, on both channels
    for start in np.arange(contact + .6, duration, SPEEDS['33']):
        tick = crackle(.28, 26)
        for track in channels:
            add(track, start, tick)
    sound = np.stack(channels, axis=1)
    sound = np.tanh(sound * 1.1) / 1.1                            # soften peaks
    sound *= np.clip((duration - t) / .6, 0, 1)[:, None] ** .7    # fade before the music
    with wave.open(str(path), 'wb') as f:
        f.setnchannels(2)
        f.setsampwidth(2)
        f.setframerate(rate)
        f.writeframes((np.clip(sound, -1, 1) * 32767).astype('<i2').tobytes())


def simple_needle_drop(path, duration=2.2, rate=44100):
    """A shorter, plainer needle drop sound."""
    rng = np.random.default_rng(33)
    n = int(duration * rate)
    t = np.arange(n) / rate
    thump = .5 * np.sin(2 * np.pi * 65 * t) * np.exp(-t * 18)
    thump[:600] += .25 * rng.standard_normal(600) * np.linspace(1, 0, 600)
    channels = []
    for _ in range(2):
        hiss = np.convolve(rng.standard_normal(n), np.ones(6) / 6, 'same') * .018
        hum = .012 * np.sin(2 * np.pi * 50 * t)
        crackles = np.zeros(n)
        for start in rng.integers(int(.05 * rate), n - 200, int(duration * 22)):
            length = int(rng.integers(15, 120))
            crackles[start:start + length] += (rng.standard_normal(length)
                                               * np.exp(-np.arange(length) / (length / 5))
                                               * rng.uniform(.03, .22))
        channels.append(thump + hiss + hum + crackles)
    sound = np.stack(channels, axis=1)
    sound *= np.clip((duration - t) / .35, 0, 1)[:, None]
    with wave.open(str(path), 'wb') as f:
        f.setnchannels(2)
        f.setsampwidth(2)
        f.setframerate(rate)
        f.writeframes((np.clip(sound, -1, 1) * 32767).astype('<i2').tobytes())


def with_needle_drop(audio, tmp_dir, style='rich'):
    """Replace the silence at the start of the audio with the needle sound."""
    needle = Path(tmp_dir) / 'needle.wav'
    (simple_needle_drop if style == 'simple' else needle_drop)(needle)
    if not audio:
        return needle
    audio_duration(audio)                     # check that the audio is readable
    result = Path(tmp_dir) / 'full_audio.wav'
    ffmpeg('-i', needle, '-protocol_whitelist', 'file', '-i', audio, '-filter_complex',
           '[1:a:0]aresample=44100,aformat=sample_fmts=s16:channel_layouts=stereo,'
           'silenceremove=start_periods=1:start_threshold=-50dB[music];'
           '[0:a][music]concat=n=2:v=0:a=1[a]', '-map', '[a]', '-t', MAX_DURATION, result)
    return result


def generate(cover, label, out_dir, name='vinyl', audio=None, outputs=('mp4',),
             format_='original', speed='33', duration=None, progress=lambda p: None,
             background='blur', text=None, needle=False, ring=None, blocks=None):
    """Create the requested files in `out_dir` and return their paths.

    duration=None: the length of the audio if there is one, else 18 seconds.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    turn = SPEEDS[speed]
    scene = Scene(cover, label, text, ring, blocks, speed)
    frame = Frame(format_, cover, background, text)
    series = {}                               # series name -> frames per second
    if {'mp4', 'webm'} & set(outputs):
        series['v'] = 30
    if 'gif' in outputs:
        series['g'] = 25
    total = sum(round(turn * f) for f in series.values()) or 1
    done = 0
    results = []
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        music = audio
        if needle and {'mp4', 'webm'} & set(outputs):
            audio = with_needle_drop(audio, tmp, needle)
        if duration is None:
            duration = audio_duration(audio) if music else 18
        elif music:
            audio_duration(music)             # check that the audio is readable
        duration = min(max(duration, 1), MAX_DURATION)

        def render(job):
            prefix, i, n = job
            frame.image(scene.image(360 * i / n)).save(tmp / f'{prefix}{i:03d}.png', compress_level=1)

        jobs = [(prefix, i, round(turn * fps)) for prefix, fps in series.items()
                for i in range(round(turn * fps))]
        with ThreadPoolExecutor(min(os.cpu_count() or 1, 6)) as pool:
            for _ in pool.map(render, jobs):
                done += 1
                progress(0.85 * done / total)
        for output in outputs:
            path = out_dir / f'{name}.{output}'
            if output == 'png':
                frame.image(scene.image(0)).save(path)
            elif output == 'gif':
                width = min(FORMATS[format_][0], 900 if format_ == 'original' else 600)
                ffmpeg('-framerate', 25, '-i', tmp / 'g%03d.png', '-vf',
                       f'scale={width}:-1:flags=lanczos,split[a][b];[a]palettegen[p];'
                       '[b][p]paletteuse=dither=sierra2_4a', '-loop', 0, path)
            else:
                # encode a single revolution, then repeat it without re-encoding
                loop = tmp / f'loop.{output}'
                video = (['-c:v', 'libx264', '-crf', 18] if output == 'mp4'
                         else ['-c:v', 'libvpx-vp9', '-crf', 30, '-b:v', 0, '-row-mt', 1])
                ffmpeg('-framerate', 30, '-i', tmp / 'v%03d.png', *video, '-pix_fmt', 'yuv420p', loop)
                args = ['-stream_loop', -1, '-i', loop]
                if audio:
                    args += ['-protocol_whitelist', 'file', '-i', audio, '-map', '0:v', '-map', '1:a:0',
                             '-c:a', 'aac' if output == 'mp4' else 'libopus', '-b:a', '192k',
                             '-af', 'apad']   # pad with silence if the audio is shorter
                args += ['-c:v', 'copy', '-t', f'{duration:.3f}']
                if output == 'mp4':
                    args += ['-movflags', '+faststart']
                ffmpeg(*args, path)
            results.append(path)
    progress(1.0)
    return results


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument('cover', help='square cover image')
    p.add_argument('label', nargs='?', help='record label image (default: made from the cover)')
    p.add_argument('-o', '--outputs', nargs='+', choices=OUTPUTS, default=['mp4'])
    p.add_argument('-d', '--directory', default='.', help='output directory')
    p.add_argument('-f', '--format', choices=FORMATS, default='original')
    p.add_argument('-s', '--speed', choices=SPEEDS, default='33')
    p.add_argument('--duration', type=float, help='seconds (default: audio length, else 18)')
    p.add_argument('--audio', help='audio file added to MP4 / WebM')
    p.add_argument('--needle', nargs='?', const='rich', choices=('rich', 'simple'),
                   help='needle drop sound, replacing the initial silence')
    p.add_argument('--background', default='blur', help="blur (blurred cover), white or '#rrggbb'")
    p.add_argument('--title', default='')
    p.add_argument('--subtitle', default='')
    p.add_argument('--font', help='TTF or OTF file')
    p.add_argument('--color', default='#222222', help='text colour')
    p.add_argument('--size', type=float, default=1.0, help='text size (1 = normal)')
    p.add_argument('--placement', nargs='+', choices=PLACEMENTS, default=['below'])
    p.add_argument('--outline', action='store_true', help='outline around the text')
    p.add_argument('--ring', action='store_true', help='curved text around the label')
    p.add_argument('--blocks', choices=('auto', 'always', 'never'), default='auto',
                   help='text blocks on the label (auto: only without a label image)')
    p.add_argument('--artist', default='')
    p.add_argument('--side', default='SIDE A')
    p.add_argument('--reference', default='')
    p.add_argument('--tracks', default='', help='lines separated by |')
    o = p.parse_args()
    try:
        text = Text(o.title, o.subtitle, o.font, o.color, o.size, o.placement, o.outline)
        blocks = None
        if o.blocks == 'always' or (o.blocks == 'auto' and not o.label):
            blocks = {'title': o.title or Path(o.cover).stem, 'artist': o.artist or o.subtitle,
                      'side': o.side, 'reference': o.reference, 'tracks': o.tracks.replace('|', '\n')}
        for path in generate(o.cover, o.label, o.directory, f'{Path(o.cover).stem}_vinyl',
                             o.audio, o.outputs, o.format, o.speed, o.duration,
                             background=o.background, text=text, needle=o.needle,
                             ring=RING_TEXTS if o.ring else None, blocks=blocks):
            print(path)
    except ValueError as e:
        p.error(str(e))


if __name__ == '__main__':
    main()

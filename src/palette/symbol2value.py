import sys
import string
import bisect
import random

import numpy as np
from PIL import Image, ImageDraw, ImageFilter
from sklearn.preprocessing import QuantileTransformer

from rendering.ansi_colors_parser import strip_ansi_codes, parse_ansi_colors
from rendering.ansi_colorizer import reset_code, set_char_fg_256_color_code, set_char_bg_256_color_code


PALETTES = {
    'asciis': list(filter(lambda a: a.isprintable(), string.printable)),
    'minimal': ['@', '+', ' '],
    'minimal-diverse': ['@', '+', '\'', '.', ' '],  # includes ' and .
    'line-asciis': ['|', '<', '>', '+', '=', '-', '/', '\\', '_', ' '],
    'extended-asciis': bytes(range(32, 256)).decode('cp437')
}


def get_asciis():
    return list(filter(lambda a: a.isprintable(), string.printable))


def add_ansi_256_colors_inversions(
        symbols: list[str],
        fg_ansi_256_id=7,
        bg_ansi_256_id=0):
    char_set_with_inversions = []
    for a in symbols:
        char_set_with_inversions.append(
            set_char_fg_256_color_code(fg_ansi_256_id)
            + set_char_bg_256_color_code(bg_ansi_256_id)
            + a + reset_code())
        char_set_with_inversions.append(
            set_char_fg_256_color_code(bg_ansi_256_id)
            + set_char_bg_256_color_code(fg_ansi_256_id)
            + a + reset_code())
    return char_set_with_inversions


def add_ansi_256_colors_grayscale(
        symbols: list[str],
        num_colors=24,
        use_fg=True,
        use_bg=True):
    if (num_colors > 24 or num_colors < 2):
        raise Exception("num_colors should be < 24 and > 1")
    if (not (use_fg or use_bg)):
        return symbols

    ids = np.unique(
        np.linspace(
            232,
            255,
            num_colors,
            endpoint=True,
            dtype=np.int32))

    fgs = [(-1, '')]
    if use_fg:
        fgs = map(set_char_fg_256_color_code, ids)
        fgs = list(zip(ids, fgs))
    bgs = [(-1, '')]
    if use_bg:
        bgs = map(set_char_bg_256_color_code, ids)
        bgs = list(zip(ids, bgs))

    prefixes = []
    for fg_id, fg in fgs:
        for bg_id, bg in bgs:
            if (fg_id != bg_id):
                prefixes.append(fg + bg)

    grayscale_syms = []
    for sym in symbols:
        for prefix in prefixes:
            grayscale_syms.append(prefix + sym + reset_code())

    return grayscale_syms


def add_ansi_256_colors(symbols):
    colored_syms = []
    for sym in symbols:
        for fg in range(0, 256):
            for bg in range(0, 256):
                if (fg == bg):
                    continue
                colored = set_char_fg_256_color_code(fg) \
                    + set_char_bg_256_color_code(bg) \
                    + sym \
                    + reset_code()
                colored_syms.append(colored)
    return colored_syms


def normalize_values(colors: list[np.ndarray]):
    flat_all = np.concatenate([arr.ravel() for arr in colors]).reshape(-1, 1)

    qt = QuantileTransformer(output_distribution='uniform',
                             n_quantiles=len(colors),
                             subsample=len(colors))
    transformed_flat = qt.fit_transform(flat_all).ravel()

    sizes = [arr.size for arr in colors]
    split_indices = np.cumsum(sizes)[:-1]

    return [
        chunk.reshape(arr.shape)
        for chunk, arr in zip(np.split(transformed_flat, split_indices), colors)
    ]


def _render_symbol_images(
        symbols,
        font,
        bg_color=(0, 0, 0),
        fg_color=(255, 255, 255),
        grayscale=True,
        blur_radius: float = 2.0):
    width, height = 0, 0
    for sym in symbols:
        sym = strip_ansi_codes(sym)
        width = max(width, font.getbbox(sym)[2])
        height = max(height, font.getbbox(sym)[3])

    # adding some margin
    width += 2
    height += 2

    colors = []
    for sym in symbols:
        sym_info = parse_ansi_colors(sym)
        if (sym_info.get("fg_color") is None):
            sym_info["fg_color"] = fg_color
        if (sym_info.get("bg_color") is None):
            sym_info["bg_color"] = bg_color

        img = Image.new(
            mode="RGB",
            size=(width, height),
            color=sym_info["bg_color"])

        img_d = ImageDraw.Draw(img)
        img_d.text(
            (width / 2, height / 2),
            sym_info["chars"],
            font=font,
            fill=sym_info["fg_color"],
            anchor='mm')

        if blur_radius:
            img = img.filter(ImageFilter.GaussianBlur(radius=blur_radius))

        if grayscale:
            img = img.convert("L")
        colors.append(img)

    return colors


def make_symbol2value_map(
        symbols,
        font,
        val_width,
        val_height,
        bg_color=(0, 0, 0),
        fg_color=(255, 255, 255),
        grayscale=True,
        normalize=False) -> dict[str, np.ndarray]:
    images = _render_symbol_images(
        symbols=symbols,
        font=font,
        bg_color=bg_color,
        fg_color=fg_color,
        grayscale=grayscale,
        blur_radius=2.0)

    colors = []
    for img in images:
        res_img = img.resize((val_width, val_height), Image.Resampling.BOX)
        res_arr = np.array(res_img) / 255
        colors.append(res_arr)

    if normalize:
        colors = normalize_values(colors)

    return {s: c for s, c in zip(symbols, colors)}


def make_symbol2value_dataset(
        symbols: list[str],
        font,
        val_width: int,
        val_height: int,
        bg_color=(0, 0, 0),
        fg_color=(255, 255, 255),
        grayscale=True,
        normalize=False,
        rotation_range: tuple[float, float] = (-10.0, 10.0),
        shift_range: tuple[float, float] = (-0.5, 0.5),
        scale_range: tuple[float, float] = (0.5, 1.5),
        blur_range: tuple[float, float] = (0.0, 3.0),
        brightness_range: tuple[float, float] = (0.9, 1.1),
        noise_std_range: tuple[float, float] = (0.0, 0.02),
        num_samples: int = 1,
        random_seed: int | None = None
) -> dict[str, list[np.ndarray]]:
    if val_width <= 0 or val_height <= 0:
        raise ValueError("val_width and val_height must be positive")
    if num_samples < 1:
        raise ValueError("num_samples must be at least 1")

    if not symbols:
        return {}

    rng = np.random.default_rng(random_seed)

    rendered = _render_symbol_images(
        symbols=symbols,
        font=font,
        bg_color=bg_color,
        fg_color=fg_color,
        grayscale=grayscale,
        blur_radius=0.0)

    images = []
    image_symbols = []
    for symbol, source_image in zip(symbols, rendered):
        width, height = source_image.size

        for _ in range(num_samples):
            rotation = float(rng.uniform(*rotation_range))
            shift_x = float(rng.uniform(*shift_range))
            shift_y = float(rng.uniform(*shift_range))
            scale_x = float(rng.uniform(*scale_range))
            scale_y = float(rng.uniform(*scale_range))
            scaled_size = (
                max(1, round(width * scale_x)),
                max(1, round(height * scale_y)))
            scaled_image = source_image.resize(
                scaled_size, Image.Resampling.BICUBIC)
            image = Image.new(source_image.mode, source_image.size)
            image.paste(
                scaled_image,
                ((width - scaled_size[0]) // 2,
                 (height - scaled_size[1]) // 2))
            image = image.rotate(
                rotation,
                resample=Image.Resampling.BICUBIC,
                expand=False)

            shift = (shift_x * width, shift_y * height)
            image = image.transform(
                image.size,
                Image.Transform.AFFINE,
                (1, 0, -shift[0], 0, 1, -shift[1]),
                resample=Image.Resampling.BICUBIC)
            image = image.resize(
                (val_width, val_height), Image.Resampling.BOX)
            blur_radius = float(rng.uniform(*blur_range))
            if blur_radius:
                image = image.filter(
                    ImageFilter.GaussianBlur(radius=blur_radius))
            image_values = np.asarray(image, dtype=np.float32) / 255
            image_values *= rng.uniform(*brightness_range)
            noise_std = rng.uniform(*noise_std_range)
            if noise_std:
                image_values += rng.normal(
                    0.0, noise_std, size=image_values.shape)
            images.append(np.clip(image_values, 0, 1))
            image_symbols.append(symbol)

    if normalize:
        images = normalize_values(images)

    symbol2images = {symbol: [] for symbol in symbols}
    for symbol, image in zip(image_symbols, images):
        symbol2images[symbol].append(image)

    return symbol2images


def stream_width_aligned_permutations(symbols, font, skip_chance=0.0):
    str_widths = [(s, font.getbbox(s)[2]) for s in symbols]
    str_widths = sorted(str_widths, key=lambda s_w: s_w[1])

    max_s, max_width = str_widths.pop()
    yield max_s

    widths = [w for _, w in str_widths]
    symbs = [s for s, _ in str_widths]

    yielded = set()
    yielded.add(max_s)

    while str_widths:
        curr_str, curr_width = str_widths.pop()
        if curr_str in yielded:
            continue

        rest_width = max_width - curr_width

        max_fit_idx = bisect.bisect_right(widths, rest_width)

        if max_fit_idx == 0 and random.random() > skip_chance:
            yield curr_str
            yielded.add(curr_str)
            continue

        for i in range(max_fit_idx):
            next_str = curr_str + symbs[i]
            next_width = curr_width + widths[i]
            str_widths.append((next_str, next_width))


def symbols_sorted(symbols, font):
    symbol2brightness = make_symbol2value_map(
        symbols=symbols,
        font=font,
        val_height=1,
        val_width=1,
        normalize=True)
    symb_brs = [(s, b[0][0]) for s, b in symbol2brightness.items()]
    symb_brs = sorted(symb_brs, key=lambda s_b: s_b[1])
    return list(map(lambda s_b: s_b[0], symb_brs))

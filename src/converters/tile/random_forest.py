import numpy as np
from PIL import Image
from PIL.ImageFont import FreeTypeFont
from sklearn.ensemble import RandomForestClassifier

from converters.tile.tile_converter import TileConverter
from palette.symbol2value import make_symbol2value_dataset


def symbol2images_to_xy(
        symbol2images: dict[str, list[np.ndarray]]
) -> tuple[np.ndarray, np.ndarray]:
    features = []
    labels = []
    for symbol, images in symbol2images.items():
        features.extend(image.reshape(-1) for image in images)
        labels.extend([symbol] * len(images))
    return np.asarray(features), np.asarray(labels)


class Tile2SymbRandomForest(TileConverter):
    def __init__(
            self,
            symbols: list[str],
            font: FreeTypeFont,
            val_wh: tuple[int, int] = (3, 6),
            bg_color=0,
            fg_color=255,
            rotation_range: tuple[float, float] = (-10.0, 10.0),
            shift_range: tuple[float, float] = (-1.0, 1.0),
            scale_range: tuple[float, float] = (0.5, 1.5),
            blur_range: tuple[float, float] = (0.0, 3.0),
            brightness_range: tuple[float, float] = (0.9, 1.1),
            noise_std_range: tuple[float, float] = (0.0, 0.02),
            num_samples: int = 32,
            n_estimators: int = 100,
            max_depth: int | None = None,
            random_state: int | None = None,
            n_jobs: int | None = None,
            predict_random: bool = False) -> None:
        if not symbols:
            raise ValueError("symbols must not be empty")

        self.symbols = symbols
        self.val_wh = val_wh
        self.predict_random = predict_random
        self.rng = np.random.default_rng(random_state)

        symbol2images = make_symbol2value_dataset(
            symbols=symbols,
            font=font,
            val_width=val_wh[0],
            val_height=val_wh[1],
            bg_color=bg_color,
            fg_color=fg_color,
            grayscale=True,
            normalize=True,
            rotation_range=rotation_range,
            shift_range=shift_range,
            scale_range=scale_range,
            blur_range=blur_range,
            brightness_range=brightness_range,
            noise_std_range=noise_std_range,
            num_samples=num_samples,
            random_seed=random_state)

        features, labels = symbol2images_to_xy(symbol2images)
        self.classifier = RandomForestClassifier(
            n_estimators=n_estimators,
            max_depth=max_depth,
            random_state=random_state,
            n_jobs=n_jobs)
        self.classifier.fit(features, labels)

    def tile2symbol(self, tile: np.ndarray) -> str:
        tile = np.asarray(tile)
        if tile.ndim == 3:
            if tile.shape[2] != 3:
                raise ValueError("tile must be grayscale or RGB")
            tile = np.asarray(Image.fromarray(
                self._to_uint8(tile), mode="RGB").convert("L"))
        elif tile.ndim != 2:
            raise ValueError("tile must be a two-dimensional grayscale or RGB image")

        if tile.size == 0:
            raise ValueError("tile must not be empty")

        tile = Image.fromarray(self._to_uint8(tile), mode="L")
        tile = tile.resize(self.val_wh, Image.Resampling.BOX)
        features = np.asarray(tile, dtype=np.float32).reshape(1, -1) / 255
        if self.predict_random:
            probabilities = self.classifier.predict_proba(features)[0]
            class_index = self.rng.choice(
                len(self.classifier.classes_), p=probabilities)
            return str(self.classifier.classes_[class_index])
        return str(self.classifier.predict(features)[0])

    @staticmethod
    def _to_uint8(image: np.ndarray) -> np.ndarray:
        image = np.asarray(image)
        if np.issubdtype(image.dtype, np.floating) and image.size:
            if not np.isfinite(image).all() or image.min() < 0:
                raise ValueError("tile pixel values must be finite and non-negative")
            if image.max() <= 1:
                image = image * 255
        return np.clip(image, 0, 255).astype(np.uint8)

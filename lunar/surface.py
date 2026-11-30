"""PDS inputs, lunar projection and preparation of the common rover grid."""

import csv
import hashlib
import json
import math
from pathlib import Path
import re
import sys
import warnings

import fiona
import numpy as np
from pyproj import CRS, Transformer
import rasterio
from rasterio import Affine
from rasterio.coords import BoundingBox
from rasterio.features import geometry_mask
from rasterio.warp import Resampling, reproject, transform_bounds, transform_geom
from rasterio.windows import from_bounds
from scipy.ndimage import label as label_components
import yaml


RADIUS = 1_737_400
MOON = CRS.from_proj4(f"+proj=longlat +R={RADIUS}")
TERMINALS = ("B", "C", "V1", "V2", "A", "M")
NODATA, GEOLOGY, STEEP, OUTSIDE, CLOSURE, COVERAGE = (1, 2, 4, 8, 16, 32)
RASTER_NAMES = ("dem_m", "slope_deg", "tri_m", "rock_fraction", "blocked", "cost")
CONNECTIVITY = "8-neighbour, both orthogonals required for diagonals"


def write_json(path, data):
    temp = path.with_name(f".{path.name}.tmp")
    temp.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    temp.replace(path)


def write_csv(path, records):
    fields = list(dict.fromkeys(key for record in records for key in record))
    temp = path.with_name(f".{path.name}.tmp")
    with temp.open("w", encoding="utf-8", newline="") as handle:
        if fields:
            writer = csv.DictWriter(handle, fields)
            writer.writeheader()
            writer.writerows(records)
    temp.replace(path)


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def digest(path):
    checksum = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            checksum.update(chunk)
    return checksum.hexdigest()


def config_digest(settings):
    return hashlib.sha256(json.dumps(settings, sort_keys=True).encode()).hexdigest()


class Config:
    def __init__(self, path):
        self.path = Path(path).resolve()
        self.settings = yaml.safe_load(self.path.read_text(encoding="utf-8"))
        self.root = self.path.parent
        self.sha256 = digest(self.path)

    def file(self, name):
        return self.root / self.settings["paths"][name]

    def prep_key(self, slope_limit):
        settings = {key: self.settings.get(key) for key in ("grid", "terrain", "pds")}
        settings["slope_limit"] = slope_limit
        settings["targets"] = digest(self.file("targets"))
        crs, _, _, _ = lunar_window(self.settings["grid"])
        settings["geology"] = zone_geometries(self.file("zones"), crs, "geology")
        return config_digest(settings)


def require_moon(crs, name):
    if not crs:
        raise ValueError(f"{name}: отсутствует CRS")
    crs = CRS.from_user_input(crs)
    ellipsoid = crs.ellipsoid
    if not (math.isclose(ellipsoid.semi_major_metre, RADIUS, abs_tol=1)
            and math.isclose(ellipsoid.semi_minor_metre, RADIUS, abs_tol=1)):
        raise ValueError(f"{name}: несовместимая лунная CRS ({crs.name})")
    return crs


def pds_field(text, name):
    match = re.search(rf"^\s*{re.escape(name)}\s*=\s*([^\r\n]+)", text, re.M)
    return match[1].split("<", 1)[0].strip().strip("\"'") if match else None


def detached_image(label_path, image, *, missing_ok=False):
    if not image or Path(image).name != image:
        raise ValueError(f"{label_path}: требуется внешняя ссылка ^IMAGE на IMG")
    try:
        files = [p for p in label_path.parent.iterdir()
                 if p.is_file() and p.name.casefold() == image.casefold()]
    except FileNotFoundError:
        if missing_ok:
            return None
        raise
    for path in files:
        if path.name == image:
            return path
    if len(files) == 1:
        return files[0]
    if missing_ok and not files:
        return None
    raise ValueError(f"{label_path}: отсутствует или неоднозначен {label_path.parent / image}")


def pds_info(label_path, spec):
    if not label_path.is_file():
        raise ValueError(f"Ожидается метка PDS3: {label_path}")
    text = label_path.read_text(encoding="ascii")
    image_path = detached_image(label_path, pds_field(text, "^IMAGE"))
    expected_bytes = int(pds_field(text, "RECORD_BYTES")) * int(pds_field(text, "FILE_RECORDS"))
    if image_path.stat().st_size != expected_bytes:
        raise ValueError(f"{image_path}: размер не соответствует {label_path} ({expected_bytes} байт)")
    metadata = {"version": pds_field(text, "PRODUCT_VERSION_ID")}
    for name, path in (("label", label_path), ("image", image_path)):
        metadata[name] = {"path": str(path), "url": spec[f"{name}_url"],
                          "size": path.stat().st_size, "mtime_ns": path.stat().st_mtime_ns, "sha256": digest(path)}
    return metadata


def windows_array(ds, bounds, crs, padding=4):
    src_crs = require_moon(ds.crs, ds.name)
    cut = transform_bounds(crs, ds.crs, *bounds, densify_pts=64)
    if ds.transform.b or ds.transform.d or ds.transform.e >= 0:
        raise ValueError(f"{ds.name}: требуется северная ориентация строк")
    window = from_bounds(*cut, ds.transform)
    col = max(0, math.floor(window.col_off) - padding)
    row = max(0, math.floor(window.row_off) - padding)
    end_col = min(ds.width, math.ceil(window.col_off + window.width) + padding)
    end_row = min(ds.height, math.ceil(window.row_off + window.height) + padding)
    if end_col <= col or end_row <= row:
        raise ValueError(f"{ds.name}: нет покрытия окна")
    window = rasterio.windows.Window(col, row, end_col - col, end_row - row)
    # RasterIO returns storage samples. PDS scale and offset are band metadata.
    samples = ds.read(1, window=window, masked=True)
    values = samples.astype(np.float32).filled(np.nan)
    transform = ds.window_transform(window)
    # Explicit invalid neighbours make fractional source-edge coverage visible to GDAL.
    top, bottom = int(row == 0), int(end_row == ds.height)
    left, right = int(col == 0), int(end_col == ds.width)
    if top or bottom or left or right:
        values = np.pad(values, ((top, bottom), (left, right)), constant_values=np.nan)
        transform *= Affine.translation(-left, -top)
    return values, transform, src_crs


def warp(source, src_transform, src_crs, affine, crs, shape, resampling, fill=np.nan):
    dst = np.full(shape, fill, dtype=np.float32)
    reproject(source, dst, src_transform=src_transform, src_crs=src_crs, src_nodata=np.nan,
              dst_transform=affine, dst_crs=crs, dst_nodata=fill, resampling=resampling)
    return dst


def read_pds(path, spec, bounds, affine, crs, shape, kind):
    info = pds_info(path, spec)
    # GDAL PDS resolves detached ^IMAGE names case-insensitively.
    with rasterio.open(path) as ds:
        samples, src_affine, src_crs = windows_array(ds, bounds, crs)
        raw_dtype = np.dtype(ds.dtypes[0])
        info.update(driver=ds.driver, src_crs=src_crs.to_wkt(), src_affine=list(ds.transform)[:6],
                    src_shape=list(ds.shape), window_affine=list(src_affine)[:6],
                    driver_scale=ds.scales[0], driver_offset=ds.offsets[0],
                    read_applies_scale=False, raw_dtype=raw_dtype.name)
        if kind == "dem":
            if raw_dtype.kind != "f" or not math.isclose(ds.offsets[0], 1737.4, abs_tol=0.001):
                raise ValueError(f"{path}: ожидался SLDEM2015 FLOAT с опорным радиусом 1737,4 км")
            samples *= 1000
            metric = warp(samples, src_affine, src_crs, affine, crs, shape, Resampling.bilinear)
            coverage = warp(np.isfinite(samples).astype("float32"), src_affine, src_crs,
                            affine, crs, shape, Resampling.bilinear, fill=0)
            metric[coverage < 1 - 1e-6] = np.nan
            info["conversion"] = "relative elevation m = 1000 * DN"
        else:
            if raw_dtype.kind != "i" or not math.isclose(ds.scales[0], 0.001) or ds.offsets[0] != 0:
                raise ValueError(f"{path}: ожидался Diviner RA в целых DN с масштабом 0,001")
            samples[samples == -32768] = np.nan
            invalid = (samples < 0) | (samples > 1000)
            info["invalid_dn_in_source_window"] = int(invalid.sum())
            print(f"{path.name}: вне [0, 1] в исходном окне {invalid.sum()} значений RA", file=sys.stderr)
            samples[invalid] = np.nan
            samples *= 0.001
            metric = warp(samples, src_affine, src_crs, affine, crs, shape, Resampling.average)
            coverage = warp(np.isfinite(samples).astype("float32"), src_affine, src_crs,
                            affine, crs, shape, Resampling.average, fill=-1)
            metric[coverage < 1 - 1e-6] = np.nan
            info["conversion"] = "RA = 0.001 * DN, excluding DN=-32768 and RA outside [0,1]"
    return metric, info


def terrain_derivatives(z, spacing):
    center = z[1:-1, 1:-1]
    dx = (z[1:-1, 2:] - z[1:-1, :-2]) / (2 * spacing)
    dy = (z[2:, 1:-1] - z[:-2, 1:-1]) / (2 * spacing)
    slope = np.degrees(np.arctan(np.hypot(dx, dy)))
    tri = np.zeros_like(center)
    for row in range(3):
        for col in range(3):
            if (row, col) != (1, 1):
                tri += np.abs(z[row:row + center.shape[0], col:col + center.shape[1]] - center)
    tri /= 8
    slope[~np.isfinite(tri)] = np.nan
    return center, slope, tri


def lunar_window(grid):
    west, south, east, north = grid["bounds_lon_lat"]
    lon, lat = grid["center_lon_lat"]
    crs = CRS.from_proj4(f"+proj=aeqd +R={RADIUS} +lat_0={lat} +lon_0={lon} +units=m")
    transform = Transformer.from_crs(MOON, crs, always_xy=True)
    xs = [*np.linspace(west, east, 129), *([east] * 129),
          *np.linspace(east, west, 129), *([west] * 129)]
    ys = [*([south] * 129), *np.linspace(south, north, 129),
          *([north] * 129), *np.linspace(north, south, 129)]
    x, y = transform.transform(xs, ys)
    polygon = {"type": "Polygon", "coordinates": [[*zip(x, y), (x[0], y[0])]]}
    step = grid["cell_m"]
    left, top = math.floor(min(x) / step) * step, math.ceil(max(y) / step) * step
    width = math.ceil((max(x) - left) / step)
    height = math.ceil((top - min(y)) / step)
    affine = Affine(step, 0, left, 0, -step, top)
    return crs, affine, (height, width), polygon


def zone_geometries(path, crs, kind):
    if not path.is_file():
        raise ValueError(f"Отсутствует файл полигонов: {path}")
    if kind not in fiona.listlayers(path):
        raise ValueError(f"{path}: отсутствует слой {kind}")
    with fiona.open(path, layer=kind) as src:
        source_crs = require_moon(src.crs_wkt, f"{path}:{kind}")
        zones = []
        for feature in src:
            geom = feature.geometry
            if geom is None or geom.type not in {"Polygon", "MultiPolygon"}:
                raise ValueError(f"{path}:{kind}:{feature.id}: требуется полигон")
            zones.append(dict(transform_geom(source_crs, crs, geom)))
        return zones


def make_mask(geometries, shape, affine):
    if not geometries:
        return np.zeros(shape, dtype=bool)
    return geometry_mask(geometries, shape, affine, all_touched=True, invert=True)


def cost_grid(dem, slope, tri, ra, polygons, outside, terrain, limit):
    blocked = np.zeros(dem.shape, dtype=np.uint8)
    blocked[~(np.isfinite(dem) & np.isfinite(slope) & np.isfinite(tri) & np.isfinite(ra))] |= NODATA
    blocked[polygons] |= GEOLOGY
    blocked[slope > limit] |= STEEP
    blocked[outside] |= OUTSIDE
    allowed = blocked == 0
    if not allowed.any():
        raise ValueError("В пределах окна нет ячеек с полным покрытием и допустимым уклоном")
    p95 = float(np.percentile(tri[allowed], 95))
    low, high = terrain["slope_ramp_deg"]
    u = np.clip((slope[allowed] - low) / (high - low), 0, 1)
    t = np.minimum(tri[allowed] / p95, 1) if p95 else 0
    sw, rw, tw = terrain["coefficients"]
    cost = np.full(dem.shape, np.nan, dtype=np.float32)
    cost[allowed] = 1 + sw * u**2 + rw * ra[allowed] + tw * t
    return blocked, cost, p95


def grid_targets(path, grid, crs, affine, shape):
    records = read_csv(path)
    if len(records) != len(TERMINALS) or {r["id"] for r in records} != set(TERMINALS):
        raise ValueError(f"{path}: требуются уникальные B, C, V1, V2, A и M")
    west, south, east, north = grid["bounds_lon_lat"]
    transform = Transformer.from_crs(MOON, crs, always_xy=True)
    result = []
    for name in TERMINALS:
        record = next(r for r in records if r["id"] == name)
        lon, lat = float(record["lon_e_deg"]), float(record["lat_n_deg"])
        if not (west <= lon <= east and south <= lat <= north):
            raise ValueError(f"{path}:{name}: координаты ({lon}, {lat}) вне окна")
        weight = float(record["weight"])
        if not math.isfinite(weight) or weight <= 0:
            raise ValueError(f"{path}:{name}: вес должен быть положительным")
        x, y = transform.transform(lon, lat)
        col_f, row_f = ~affine * (x, y)
        row, col = math.floor(row_f), math.floor(col_f)
        if not (0 <= row < shape[0] and 0 <= col < shape[1]):
            raise ValueError(f"{path}:{name}: координаты вне растровой сетки")
        cx, cy = affine * (col + 0.5, row + 0.5)
        offset = math.hypot(cx - x, cy - y)
        if offset > affine.a / math.sqrt(2) + 1e-6:
            raise ValueError(f"{path}:{name}: ошибка привязки {offset:.2f} м")
        result.append(dict(record, row=row, col=col, weight=weight, offset_m=offset))
    if len({(r["row"], r["col"]) for r in result}) != len(TERMINALS):
        raise ValueError(f"{path}: несколько терминалов попали в одну ячейку")
    return result


def terminal_issues(blocked, terminals):
    # Legal diagonal edges add no connectivity beyond the four-neighbour graph.
    components, _ = label_components(blocked == 0)
    base = components[terminals[0]["row"], terminals[0]["col"]]
    issues = {}
    for terminal in terminals:
        row, col = terminal["row"], terminal["col"]
        if blocked[row, col]:
            issues[terminal["id"]] = f"blocked bits={blocked[row, col]}"
        elif components[row, col] != base:
            issues[terminal["id"]] = "вне допустимой компоненты базы"
    return issues


def write_raster(path, array, affine, crs):
    nodata = None if array.dtype == np.uint8 else np.nan
    with rasterio.open(path, "w", driver="GTiff", height=array.shape[0], width=array.shape[1],
                       count=1, dtype=array.dtype, transform=affine, crs=crs,
                       nodata=nodata, tiled=True, compress="deflate") as output:
        output.write(array, 1)


def prepared_dir(config, slope_limit):
    if slope_limit == config.settings["terrain"]["slope_limit_deg"]:
        return config.file("prepared")
    return config.file("prepared") / f"slope_{slope_limit:g}"


def prepare(config, slope_limit=None, allow_unreachable=False, reuse=None):
    settings = config.settings
    grid, terrain = settings["grid"], settings["terrain"]
    slope_limit = terrain["slope_limit_deg"] if slope_limit is None else slope_limit
    crs, affine, shape, polygon = lunar_window(grid)
    if reuse is None:
        fine_m = grid["dem_cell_m"]
        factor = grid["cell_m"] // fine_m
        if factor != 4 or grid["cell_m"] != 4 * fine_m:
            raise ValueError("Размер рабочей ячейки должен быть в четыре раза больше шага DEM")
        fine = affine * Affine.scale(1 / factor) * Affine.translation(-1, -1)
        fine_shape = tuple(size * factor + 2 for size in shape)
        bounds = rasterio.transform.array_bounds(*fine_shape, fine)
        spec = settings["pds"]
        raw = {name: config.file("raw") / source["label"] for name, source in spec.items()}
        for path in raw.values():
            if not path.is_file():
                raise ValueError(f"Ожидается метка PDS3: {path}")
        dem_fine, dem_info = read_pds(raw["dem"], spec["dem"], bounds, fine, crs, fine_shape, "dem")
        ra, ra_info = read_pds(raw["ra"], spec["ra"], bounds, affine, crs, shape, "ra")
        layers = terrain_derivatives(dem_fine, fine_m)
        blocks = [a.reshape(shape[0], factor, shape[1], factor) for a in layers]
        dem = blocks[0].mean(axis=(1, 3))
        slope = blocks[1].max(axis=(1, 3))
        tri = blocks[2].mean(axis=(1, 3))
        sources = {"dem": dem_info, "ra": ra_info}
    else:
        dem, slope, tri, ra = (reuse.arrays[name] for name in RASTER_NAMES[:4])
        sources = reuse.metadata["sources"]
    zones = zone_geometries(config.file("zones"), crs, "geology")
    polygons = make_mask(zones, shape, affine)
    outside = ~geometry_mask([polygon], shape, affine, invert=True)
    blocked, cost, p95 = cost_grid(dem, slope, tri, ra, polygons, outside, terrain, slope_limit)
    terminals = grid_targets(config.file("targets"), grid, crs, affine, shape)
    issues = terminal_issues(blocked, terminals)
    if issues and not allow_unreachable:
        raise ValueError(f"{config.file('targets')}: {issues}")
    output = prepared_dir(config, slope_limit)
    output.mkdir(parents=True, exist_ok=True)
    for name, array in zip(RASTER_NAMES, (dem, slope, tri, ra, blocked, cost)):
        write_raster(output / f"{name}.tif", array, affine, crs)
    write_csv(output / "targets_grid.csv", terminals)
    metadata = {"preparation_key": config.prep_key(slope_limit), "config_sha256": config.sha256,
                "sources": sources, "crs_wkt": crs.to_wkt(), "affine": list(affine)[:6],
                "shape": shape, "tri_p95_m": p95, "slope_limit_deg": slope_limit,
                "blocked_bits": {"nodata": NODATA, "geology": GEOLOGY, "slope": STEEP,
                                 "outside": OUTSIDE, "closure": CLOSURE, "coverage": COVERAGE},
                "terminal_issues": issues, "connectivity": CONNECTIVITY}
    write_json(output / "provenance.json", metadata)
    print(f"{output}: {shape[1]} × {shape[0]}, доступно {np.count_nonzero(blocked == 0)}, TRI P95={p95:.3f} м",
          flush=True)


def _same_crs(left, right):
    """Compare CRS across PROJ versions where spherical AEQD flips between EPSG:9832 and EPSG:1125."""
    if left.equals(right, ignore_axis_order=True):
        return True
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        return left.to_dict() == right.to_dict()


class Prepared:
    def __init__(self, config, slope_limit=None):
        slope_limit = config.settings["terrain"]["slope_limit_deg"] if slope_limit is None else slope_limit
        path = prepared_dir(config, slope_limit)
        metadata = path / "provenance.json"
        if not metadata.exists():
            raise ValueError(f"{metadata}: сначала выполните prepare")
        self.metadata = json.loads(metadata.read_text(encoding="utf-8"))
        key_matches = self.metadata["preparation_key"] == config.prep_key(slope_limit)
        for name, spec in config.settings["pds"].items():
            label = config.file("raw") / spec["label"]
            source = self.metadata["sources"][name]
            image = detached_image(label, Path(source["image"]["path"]).name, missing_ok=True)
            label_exists = label.is_file()
            if image is not None and not label_exists:
                raise ValueError(f"Ожидается метка PDS3: {label}")
            for kind, raw_path in (("label", label if label_exists else None), ("image", image)):
                if raw_path is None:
                    continue
                record = source[kind]
                stat = raw_path.stat()
                if stat.st_size != record["size"] or (stat.st_mtime_ns != record["mtime_ns"] and
                                                      digest(raw_path) != record["sha256"]):
                    raise ValueError(f"{raw_path}: исходник изменился, повторите prepare")
        self.crs = CRS.from_wkt(self.metadata["crs_wkt"])
        self.affine = Affine(*self.metadata["affine"])
        self.shape = tuple(self.metadata["shape"])
        self.arrays = {}
        for name in RASTER_NAMES:
            with rasterio.open(path / f"{name}.tif") as ds:
                if ds.shape != self.shape or ds.transform != self.affine or not _same_crs(CRS.from_user_input(ds.crs), self.crs):
                    raise ValueError(f"{ds.name}: сетка отличается от prepared/provenance.json")
                self.arrays[name] = ds.read(1)
        self.terminals = read_csv(path / "targets_grid.csv")
        for t in self.terminals:
            t.update(row=int(t["row"]), col=int(t["col"]), weight=float(t["weight"]),
                     lon_e_deg=float(t["lon_e_deg"]), lat_n_deg=float(t["lat_n_deg"]),
                     offset_m=float(t["offset_m"]))
        if not key_matches and not self._matches_prepared_inputs(config, slope_limit):
            raise ValueError(f"{metadata}: изменились параметры подготовки или исходные терминалы/полигоны")

    def _matches_prepared_inputs(self, config, slope_limit):
        """Verify physical equivalence when line endings or PROJ versions shift preparation_key."""
        if self.metadata.get("slope_limit_deg") != slope_limit:
            return False
        sources = self.metadata.get("sources", {})
        for name, spec in config.settings.get("pds", {}).items():
            src = sources.get(name, {})
            if (src.get("label", {}).get("url") != spec.get("label_url")
                    or src.get("image", {}).get("url") != spec.get("image_url")):
                return False
        crs, affine, shape, polygon = lunar_window(config.settings["grid"])
        if list(affine)[:6] != self.metadata["affine"] or list(shape) != self.metadata["shape"]:
            return False
        expected = grid_targets(config.file("targets"), config.settings["grid"], crs, affine, shape)
        if len(expected) != len(self.terminals):
            return False
        for a, b in zip(expected, self.terminals):
            if (a["id"] != b["id"] or a["row"] != b["row"] or a["col"] != b["col"]
                    or not math.isclose(a["weight"], b["weight"], rel_tol=0, abs_tol=1e-9)
                    or not math.isclose(float(a["lon_e_deg"]), b["lon_e_deg"], rel_tol=0, abs_tol=1e-9)
                    or not math.isclose(float(a["lat_n_deg"]), b["lat_n_deg"], rel_tol=0, abs_tol=1e-9)
                    or abs(a["offset_m"] - b["offset_m"]) >= 1e-3):
                return False
        polygons = make_mask(zone_geometries(config.file("zones"), crs, "geology"), shape, affine)
        outside = ~geometry_mask([polygon], shape, affine, invert=True)
        blocked, cost, _ = cost_grid(
            self.arrays["dem_m"], self.arrays["slope_deg"], self.arrays["tri_m"],
            self.arrays["rock_fraction"], polygons, outside, config.settings["terrain"], slope_limit)
        return (np.array_equal(blocked, self.arrays["blocked"])
                and np.allclose(cost, self.arrays["cost"], equal_nan=True, atol=1e-6, rtol=1e-6))

    @property
    def bounds(self):
        return BoundingBox(*rasterio.transform.array_bounds(*self.shape, self.affine))

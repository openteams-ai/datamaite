# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.8.0] - 2026-12-15

### Added

- A conversion test harness for object detection (#150). It checks that
  loading, writing, converting and appending YOLO and COCO datasets keeps the
  data: snapshots compare every field reachable from the dataset (images,
  boxes and their polygons, attributes and ids, image metadata, the taxonomy
  and its classes, splits, dataset info and licenses) unless its path is
  excluded or the format declares it lost. One rich generated dataset runs
  every operation and format pair; edge cases such as a single `val` split,
  `validation` splits, nested and aliased file names, class ids of 10 and
  above, a taxonomy out of id order, NumPy ids, EXIF-rotated photos, WebP and
  TIFF run on the operations they are about, and appends are explicit cases.
  Written datasets must not contain the absolute path of their source folder
  (#157), must load after being moved with the source gone, and must pass
  checks that read their files directly. Known bugs (#151, #152, #153, and
  #159 to #165, which the harness found) are expected failures only where they
  explain every difference.
  How a format joins the harness is documented in `tests/README.md`.
- The `integration` job runs the harness on real exports from CVAT, Label
  Studio, FiftyOne, Roboflow, Ultralytics and Hugging Face in the example-data
  repo (`tests/e2e/test_real_world_exports.py`). Each loader call is checked
  against the exports' contents, read from their files without datamaite
  (`tests/e2e/real_world_expected.json`), and exports of the same data from
  two tools must load the same. The job fails if an export is missing.
- Strict expected failures for two Hugging Face bugs with no issue yet: a
  class named as its id as text is renumbered by a write and reload, and
  splits with conflicting parquet `ClassLabel` tables get each other's names.
- The `dev` extra includes pyarrow, so the `integration` job also loads the
  Hugging Face parquet export.
- `load_od(..., dataset_format="huggingface_vision", bbox_format="xyxy")`
  reads `objects.bbox` as x_min, y_min, x_max, y_max (#134). The default,
  `"xywh"`, is unchanged, other values raise `ValueError`, and boxes that
  extend past an image size given in the metadata are logged.
- A "Building blocks" section in the architecture reference (#167): what
  load, validate, decode, write and convert each take and return, what each
  may import, and where transforms, adapters, decoders and validators plug in.
- `datamaite.writers.check_destination(dest, mode=..., storage_options=...)`
  runs `write()`'s mode and destination checks without changing anything, so
  slow work can fail fast on a destination `write()` would refuse (#169).
  `convert()` now uses it and is built only from public `load()` and `write()`;
  its errors are unchanged.
- Object-detection MAITE datum metadata lists each box's COCO `iscrowd` and
  `area`, in the order of `target.boxes`, so metrics such as COCO mAP can skip
  crowd regions and size objects as COCO does. `area` is the source's value
  and is listed only when every box in the image has one. Formats with no
  area or crowd flag, such as YOLO and VisDrone, add neither key.

### Changed

- **Breaking:** MAITE `color_mode="native"` applies the EXIF orientation of
  JPEG, PNG and WebP images, as `"rgb"` and `"gray"` do, so its pixels share a
  frame with the image's size and boxes (#133). Before, it kept the stored
  pixel grid (#76).
- **Breaking:** the COCO writer writes one `annotations/instances_<split>.json`
  per split when the samples are in more than one split, instead of one
  `instances.json` (#131). Samples with no split among them go to
  `instances.json`. A dataset with a single split is written to
  `instances_<split>.json` too, so the split's name is kept (a `val` split
  no longer reloads unnamed and then becomes `train` in YOLO); a dataset with
  no splits is still one `instances.json`. A custom `annotation_file_name`
  names that one file only: with splits it is not used, with a warning, as the
  loader reads only `instances*.json` files back.
- Image and video decoding go through one private interface,
  `datamaite._decoders` (#170): formats, validation, I/O and the MAITE views
  get an image or video decoder instead of importing OpenCV, PyAV or tifffile,
  and HMIE video checks read frames through the video decoder. Decoded pixels,
  probe results and findings are unchanged.
- `validate()`, `validate_annotation()`, `validate_batches()` and the
  `datamaite validate` CLI dispatch through a validator registry keyed by
  format (#168). HMIE is the only registered validator, and its results are
  unchanged. A format without a validator raises `NotImplementedError` that
  lists the formats with one. The HMIE loader no longer imports validation
  code: with `require_video=True` it reads fps, frame count and size from the
  video decoder's metadata probe instead of running the validator's frame
  integrity checks, so it no longer skips a video whose metadata reads but
  whose sample frames fail to decode; `validate()` still reports those.

### Fixed

- YOLO `mode="append"` keeps the classes already in `data.yaml` and their ids
  (#130). The appended dataset's classes are matched to them by name, and new
  names are added after them. Before, earlier boxes were relabelled. An append
  to a `data.yaml` that can't be read, belongs to a classification dataset or
  has class ids other than `0..n-1` is refused before anything is written.
  This holds with `write_data_yaml=False` too, which refuses classes
  `data.yaml` does not name. An append keeps `data.yaml`'s `path`, and lists
  new split folders relative to it. It keeps `nc` (with the new count) and
  every other key, such as Roboflow's `roboflow:`.
- The YOLO detection loader reads a missing `../x` split path (Roboflow's
  `train: ../train/images`) as `x`, as Ultralytics does, so those images load
  from `data.yaml`, and still load after an append (#130).
- The YOLO detection writer lists every split in `data.yaml` (#131). Splits
  named like `validation` or `valid` go under `val`, as Ultralytics reads them,
  and any other split (such as `holdout`) under its own name. The loader reads
  such keys back as splits, and `split="holdout"` selects them. Before, those
  splits were lost on reload. A split with a year after it, such as COCO
  2017's `train2017`, goes under its standard key (`train`), as Ultralytics
  needs a `train` key.
- The YOLO detection writer takes each image's split from `sample.split`, so
  images with nested file names such as `cam1/b.png` keep their split (#131).
- The YOLO detection loader measures images as OpenCV and Ultralytics decode
  them, with the JPEG EXIF orientation applied, and scales boxes to that size
  (#133). Before, boxes on rotated photos were scaled in the unrotated frame.
  The orientation of PNG (`eXIf`) and WebP images is read too, as OpenCV
  applies it.
  Writers and the MAITE datasets measure a sample with no stored size the
  same way, so YOLO no longer drops, and COCO no longer turns again, its boxes.
- The COCO loader turns the size, boxes and polygons of an EXIF-rotated JPEG
  (orientations 5-8) to the displayed frame when the record stores the
  unrotated size, as tools that ignore EXIF write it, and logs a warning
  (#133). RLE masks are kept as stored, with a warning. Orientations 2-4 keep
  the size, so they can't be detected and are left alone.
- With no taxonomy, the YOLO detection writer numbers class ids, NumPy ones
  included, in numeric order, so `2` comes before `10` (#134).
- The YOLO detection loader measures `.webp`, `.tif` and `.tiff` images, so
  their labels are kept (#134). Image sizes are read by a new header reader
  for PNG, GIF, BMP, JPEG, WebP and TIFF that needs no image library.
- COCO splits are kept (#131): the loader reads every `instances*.json` under
  `annotations/`, not just the first, and gives each image the split in its
  file's name (`instances_Train.json` holds split `Train`), also for an
  explicit `annotation_file`. Images are found under the root,
  `images/<split>/` (CVAT), `<split>/` (COCO 2017) or `images/`. CVAT's
  `instances_default.json` (a task with no subsets) has no split. A class id
  that a later file names differently gets its own id, with a warning, so its
  boxes keep their class through a write.
- The COCO writer keeps a sample whose image id another sample already has
  (#134): it gets a new unused id, and its boxes go with it.
- Hugging Face vision detection writes with `mode="append"` add to the
  existing `metadata.jsonl`/`metadata.csv` instead of replacing it, and never
  overwrite an existing image (#130). An append the writer can't merge (another
  metadata format, parquet metadata, a root-level metadata file, or a
  metadata file that can't be read) raises before anything is written.
- The HMIE writer gives every sequence its own snippet (#130). Before, an
  append overwrote the earlier dataset's snippets, and sequences with the same
  `video_id` overwrote each other.
- Hugging Face video classification splits other than `train`, `validation`
  and `test` (and their aliases), such as `holdout`, load back (#131). The
  writer records them in a `split` metadata column, which the loader reads; a
  folder alone can't say whether it is a split or a class.
- NumPy and other integral class ids (`np.int64`) are MAITE labels instead of
  `-1`, for detection and for classification without a taxonomy (#134).
- A Hugging Face label of `-1` means "no label" (#134): the image loads with no
  labels instead of a class named `"-1"`, and a detection category of `-1`
  gives the box no category.
- MOT15 ground truth loads with its boxes as pedestrians (#134). Its 10-column
  `gt.txt` has world coordinates where MOT16+ has class and visibility, so
  every box was class -1 and writing it back produced an empty `gt.txt`.
- **Breaking:** loaded sizes and boxes of EXIF-rotated JPEGs (YOLO always, COCO
  when the record stores the unrotated size) are now in the displayed frame,
  YOLO `data.yaml` files written by datamaite list `validation` splits under
  `val`, and YOLO class indices written without a taxonomy may change order.

## [0.7.0] - 2026-10-22

### Added

- Explanations and a Glossary in the docs (#118, DR-2.5-H-1/H-2/H-3): five
  concept-first pages (dataset protocols, full-motion video and snippets, box
  tracks, empty frames, category taxonomies and ID density) and a glossary
  of the product vocabulary, cross-linked to them.
- A System requirements reference page (#112, SR-5-H-1 / DR-2.6-H-7/H-8/H-9):
  supported Python versions, minimum and recommended hardware, with memory
  scaling with annotations rather than media, verified and supported
  architectures, and when DataMAITE needs internet access. Linked from the
  README and Installation.
- MAITE IC/OD image color mode (#84): `with_image_options(color_mode=...)` on
  `ImageClassificationDataset` and `ObjectDetectionDataset` selects `"rgb"`
  (default, unchanged `(3, H, W)` `uint8`), `"gray"` (`(1, H, W)` `uint8`), or
  `"native"` (every stored band in its stored dtype, RGB(A) order). The
  setting is the public `image_color_mode` field and applies to encoded images
  and SafeTensors tensors.
  - In `"native"`, TIFFs that OpenCV would reject or silently alter decode
    with `tifffile`: multispectral and SAR rasters with any band count,
    multi-band float, band-separate storage, RGBA, and 1-bit, `uint32`,
    64-bit, and `float16` samples. Other images stay limited to OpenCV's 1, 3,
    or 4 channels.
  - Multi-page TIFFs are read whole when the page axis is labelled as channels
    (OME-TIFF, ImageJ); other page stacks raise an error.
  - TIFFs decoded with `tifffile` are capped at 256 MiB decoded, and those
    compressed with LZW or JPEG need `pip install imagecodecs`.
  - `"native"` reads the stored pixel grid, so unlike `"rgb"` and `"gray"` it
    does not apply EXIF orientation (#76).

### Changed

- The `od`, `ic`, and `all` extras now install `tifffile` (#84), a pure-Python
  package that depends only on `numpy`.
- PyYAML is now a core dependency (#129). It has no dependencies of its own
  and replaces a built-in fallback parser for YOLO `data.yaml`.
- The VisDrone still-image loaders accept a parent of one or more
  `VisDrone2019-DET-<split>/` roots, as the VisDrone writers emit, so loading
  a write destination returns its data instead of an empty dataset. Each
  sample keeps its split; image ids gain the split-root name only when a
  stem repeats across splits.
- The MOT item target classes in `datamaite.maite._mot` are now private
  (`_MotTarget`, `_FrameTarget`); annotate against MAITE's
  `MultiobjectTrackingTarget` instead (#124). The MAITE protocol type checks
  run with pyright in CI; mypy is not checked.

### Fixed

- README brought in line with current behavior (#93): Flat MP4 writing is
  available (video only, not "planned"); flat MP4 and flat still-image folders
  are listed as output formats; the core install's dependencies include
  `fsspec` and `universal-pathlib`; Hugging Face Vision is listed among the
  round-trip writers; the VisDrone IC crop limitation now says the YOLO and
  Hugging Face Vision IC writers skip crop samples (use the VisDrone writer to
  keep crops); the CLI usage shows `-v`/`-q`/`--debug` as global flags and adds
  `stats`, `--max-findings-per-check`, `--no-cache`, and `--clean`; and
  non-HMIE validation is described accurately (the CLI rejects the format, and
  Python `validate()` raises `NotImplementedError`).
- Safety fixes (#129):
  - `write(..., mode="replace")` now refuses a `file://` `UPath` destination
    that contains the working or home directory, or the dataset's own source
    files, as it already did for plain paths. Before, it deleted them.
  - YOLO `data.yaml` is always read with PyYAML. Without it installed,
    `names: [person, car]` was read as one class named `"[person, car]"`.
  - Hugging Face detection datasets with integer `categories` and no class
    names keep their ids through a write and reload instead of being renumbered.
  - The HTML validation report escapes `<`, `>` and `&` in its embedded data,
    so a label or file name such as `<!--<script>` can no longer blank it.
  - COCO images whose `file_name` contains `\` or `:`, such as `cam1\a.png`
    or `12:00:00.png`, are now found by the loader and kept (with their boxes)
    by the writer. When the writer copies such an image, it writes it as
    `cam1_a.png` or `12_00_00.png`, and the JSON uses that name; when there
    is no image to copy, the original name is kept. Names that point outside
    the dataset are still dropped.
- Still-image conversions no longer silently drop or corrupt data. Each of
  these returned normally from `convert()`, with at most a logged warning:
  - Converting YOLO, Hugging Face, VisDrone or flat-image datasets to COCO
    wrote an empty `instances.json`. The COCO writer now gives non-integer
    image ids (relative paths, stems) fresh integer ids instead of skipping
    the sample, and fills missing `images[].width`/`height` from the image
    header. Same-named images from different splits (e.g. YOLO
    `images/train/a.jpg` and `images/val/a.jpg`) get distinct file names
    (`a.jpg`, `a_2.jpg`) instead of overwriting each other in COCO's flat
    image directory. Names that differ only in case count as the same, since
    macOS and Windows filesystems ignore case. With `include_images=False`
    nothing is copied, so names are kept as they are and a warning reports
    any that are shared.
  - VisDrone -> YOLO dropped every label, and YOLO / Hugging Face
    classification -> VisDrone wrote nothing, because those sources store no
    image dimensions. Writers that need dimensions now read them from the
    image header.
  - YOLO -> VisDrone relabelled cars as pedestrians and dropped pedestrians:
    the VisDrone writers reinterpreted source class ids against the VisDrone
    class table. A category name matching a VisDrone class (case- and
    separator-insensitive) now takes precedence over the numeric-id fallback.
    Without a `class_map`, a category name that is not a VisDrone class now
    raises `ValueError` before anything is written, naming the unmatched
    classes; pass `class_map=` to map them. Writing it under its numeric id
    could merge it with a matched class. Unnamed categories still fall back
    to their numeric id.
  - Hugging Face OD datasets whose `objects.categories` are names (the form
    datamaite's own writer emits) loaded with no integer class ids, so every
    MAITE target label was `-1`. Names now get integer ids: the `ClassLabel`
    index when a name table is present, otherwise dense ids ordered
    case-insensitively.

  A new OD/IC conversion matrix (`tests/test_image_conversion_matrix.py`)
  converts every input/output pair and checks images, class names and boxes.
- `write()` and `convert()` raise `ValueError` for `include_images=False` when
  the output writer has no such option (every writer except COCO and YOLO
  object detection). Those writers used to ignore it and copy the media anyway.
  A non-boolean `include_images` (e.g. `None`) raises `TypeError` for every
  writer, since COCO and YOLO read it as `False` and the others ignored it.
- COCO with `include_images=False`: when the source images are in more than
  one directory (e.g. YOLO `images/train/` and `images/val/`), each
  `file_name` is now its path relative to the directories' common parent
  (`train/a.jpg`), and that parent is logged, so loading with
  `images_dir=<parent>` finds every image. Bare names could not all be found
  under one `images_dir`. Sources in a single directory keep bare names, as
  do samples with no safe relative path (sources with no shared parent, or
  image bytes only), with one warning.

## [0.6.0] - 2026-10-07

### Added

- The public API is 100% type-complete and CI keeps it there (#103, TR-8-S-1):
  the `pyright` job now also runs `pyright --verifytypes datamaite
  --ignoreexternal`. Three missing annotations (`ValidationCache.stats` and the
  `loaders` / `validation` module loggers) took the score from 98.4% to 100%.
- GitLab secret detection runs in CI (#115, DSOR-4-H-1/H-2): the stock
  `Jobs/Secret-Detection.gitlab-ci.yml` template is included and its
  `secret_detection` job runs in the `dr-compliance` stage on MR and
  default-branch pipelines. A full-history gitleaks scan (143 commits) found
  no hard-coded secrets.
- `CONTRIBUTING.md`, linked from the README (#116, GR-2-H-1 / GR-3-H-1 /
  GR-4-S-3): who can contribute, how to report bugs and request features in
  GitLab Issues, the issue-to-merge-request workflow, and the GitHub Flow
  branching strategy with its deviations.
- `SECURITY.md`, linked from the README and `CONTRIBUTING.md`: how to report a
  vulnerability privately (a confidential GitLab issue, or GitHub private
  vulnerability reporting), supported versions, the CI security scanners, and
  how false positives are dismissed. Outside users can now report bugs and
  request features on the GitHub issue tracker.
- Every test is marked `required` or `optional` (#113, TR-4-H-3/H-4). Both
  markers are registered in `pyproject.toml` (`--strict-markers` stays on). A
  test is `optional` when it cannot run without an optional extra installed,
  and is marked as such in the test source; a collection hook in
  `tests/conftest.py` marks every other test `required` and rejects a test
  marked both. `pytest -m required` passes on a core install. The convention
  is documented in `tests/README.md`.
- Every tutorial now opens with a "Who this is for and where it fits" section
  (#109, DR-2.3-H-2) naming its persona (data engineer, T&E engineer, model
  developer, or data curator) and the higher-level T&E workflow its task sits
  in. The tutorials index lists each tutorial's persona.
- CDAO funding acknowledgment (#107, DR-2.2-H-2), laid out as in CheckMAITE:
  an "Authors and acknowledgment" section in the README holds the program's
  standard text with the contract number, and the docs landing page gains an
  "About the JATIC program and CDAO" section that includes it from the README.
- Markdown is checked in CI (#120, DR-3.3-H-3/H-4): markdownlint-cli2 runs in
  pre-commit (and so in the `lint` job) with `.markdownlint-cli2.yaml`, and a
  new `markdown-link-check` job checks internal and external links. Existing
  docs were brought into compliance (line wrapping, table style, fence
  languages, heading levels); no wording changed.
- MAITE Dataset components are advertised via `pyproject.toml` entry points
  (#99, IR-1-H-3): `BoxTrackDataset`, `ObjectDetectionDataset`, and
  `ImageClassificationDataset` register under the matching
  `maite.protocols.<task>.Dataset` groups, prefixed `datamaite_`.
- SafeTensors ingest in the `flat_images` loader (#74), completing IR-3.2-S-1:
  `load_od(root, dataset_format="flat_images")` now picks up `.safetensors`
  files alongside `.jpg`/`.png`/`.tif`. Layout is documented in the README:
  `(H, W)` / HWC / CHW with `C` in `{1, 3, 4}`, RGB, `__metadata__` ignored,
  one sample per image tensor with stable `<file>#<tensor>` ids. `uint16`
  scales by type max; signed integers clamp so `0` stays black; wider integers
  are not images. Containers follow official offset-cover rules (invalid files
  are skipped whole). Decode is numpy-only, header-cached, and bounded by a
  256 MiB source/output cap locally and remotely. `write` / `convert` of
  SafeTensors-backed samples raise before the destination is touched; encoded
  `flat_images` datasets remain writable.

### Changed

- Type-checked code that consumes datamaite's MAITE items now sees concrete
  types instead of `Any` (#124), so some reads that used to pass are now
  flagged, correctly: OD `meta["file_name"]` and IC `meta["split"]` are
  optional keys (use `.get()`); `ds.metadata["index2label"]` is `NotRequired`
  in MAITE's `DatasetMetadata` (use `ds.index2label()`); and a datum's metadata
  is a TypedDict, not a `dict` subtype, so annotate it with the TypedDict or
  `Mapping[str, object]` rather than `dict[...]`.
- OD datum metadata no longer surfaces a `file_name` key from a sample's
  format passthrough metadata when the sample itself has no `file_name` (#124).
  `file_name` is now typed `str`, so only the sample's own validated value is
  emitted; no built-in loader writes `file_name` into passthrough metadata.

### Fixed

- `ObjectDetectionDataset`, `ImageClassificationDataset` and `BoxTrackDataset`
  now pass static type checking (pyright and mypy) as MAITE `Dataset` /
  `FieldwiseDataset` implementations (#124). Type checkers now see `metadata`
  as the writable attribute MAITE declares; at runtime it is still rebuilt on
  each access, and assigning to it still raises `FrozenInstanceError`. Items
  are typed concretely instead of `tuple[Any, Any, dict[str, Any]]`:
  - OD: `(np.ndarray, ObjectDetectionTarget, OdDatumMetadata)`
  - IC: `(np.ndarray, np.ndarray, IcDatumMetadata)`
  - MOT: `(Iterable[DecodedFrame], MotTarget, MotDatumMetadata)`

  The datum-metadata TypedDicts declare `id`/`height`/`width` (plus optional
  `file_name`, `split`; MOT `time_base`/`size`). OD's also allows undeclared keys
  (PEP 728 `extra_items=Any`), so format-specific passthrough keys such as
  COCO `coco_url` still type-check, as `Any`, under pyright; mypy does not
  support `extra_items` yet and flags them. CI type-checks the conformance in
  `tests/type_checks/`. MAITE is only imported for type checking.
  `OdDatumMetadata` and `IcDatumMetadata` are importable from
  `datamaite.maite` for annotating downstream code; for targets, frames and MOT
  datum metadata, annotate with MAITE's own protocol types.
- Slicing a MOT target's `frame_tracks` (e.g. `target.frame_tracks[0:3]`) now
  returns a sequence of frame targets. Previously it raised `TypeError` or
  silently returned a single frame target, depending on the frame order.
- `typing_extensions>=4.13` is now a declared dependency (already installed
  via pydantic; the floor is the first release supporting `extra_items`).

## [0.5.0] - 2026-08-28

### Added

- Every registered dataset format can now be read from and written to local
  filesystems and fsspec-backed object storage, including S3, GCS, Azure, and
  `memory://`. Public loading, writing, conversion, and autodetection APIs
  accept cloud dataset roots and explicit `storage_options`.
- Flat Images and Flat MP4 now have registered writers, making them available
  as conversion destinations with copied image or video media.
- Added a manual object-storage benchmark suite covering discovery, transfers,
  destination modes, and sparse remote-video access.
- YOLO image-classification discovery is now recursive (#90): images anywhere
  below a class directory (`<split>/<class>/**/<image>`) load with the
  top-level directory as the class and the nested relative path preserved in
  the datum ID — nested subdirectories never become classes. The split-vs-flat
  layout discriminator recognises nested-only splits, so they no longer load
  empty. Autodetect `sniff` deliberately stays shallow (a nested-only root
  needs an explicit `dataset_format="yolo"`).
- YOLO image-classification loader gains a `layout` option (`"auto"` /
  `"split"` / `"flat"`, #90): a flat root whose class directory is named like
  a split and nests all its images is structurally identical to a split
  layout, so `"auto"` reads it as one — it now warns about every non-split
  directory that interpretation drops, and `layout="flat"` (or `"split"`)
  makes the intent explicit. Symlink policy is hardened and uniform: symlinked
  directories — split, class, or nested — are never descended into (a
  symlinked class directory could previously smuggle an outside tree in), and
  every discovered image must resolve inside the dataset root whether or not
  it is itself a symlink. Symlinking the dataset *root* still works; in-root
  file symlinks still load. Discovery also lists each directory exactly once
  per load (the discriminator and record building share one memoized scan).
- YOLO image-classification loader gains a native `split` option (#86), matching
  the OD loader's semantics (#78): `load_ic(root, dataset_format="yolo",
  split="validation")` loads only that split, aliases (`validation`/`valid` →
  `val`, `training` → `train`) normalise, and an explicit selection that matches
  nothing selects nothing — it never widens back to all splits. The taxonomy is
  split-local to the selection and still includes empty class directories (#81).
- CI installs the built wheel from published metadata on Python 3.10, 3.13,
  and 3.14 (`test-wheel-py310` / `test-wheel-py313` / `test-wheel-py314`, #89),
  so a broken entry point or a dependency floor that only fails off `uv.lock`
  cannot ship undetected.

### Changed

- Dataset conversion now supports local-to-cloud, cloud-to-local, and
  cloud-to-cloud routes. The `error`, `append`, and rollback-safe `replace`
  destination modes now work with object-store prefixes.
- Remote image and video media remains lazy and uses bounded range reads where
  possible. Metadata-only image dimension access no longer requires downloading
  and decoding the complete object.
- Dataset pickle and cloudpickle state excludes explicit storage credentials and
  decoded media. Process-local credentials can be rebound after transfer with
  `with_storage_options(...)`.
- Dependency management, CI, and the developer workflow now run on **uv**
  instead of Poetry (#60). `uv.lock` is the lock file of record and CI fails if
  it has drifted from `pyproject.toml` (`uv lock --check`); `poetry.lock` is
  removed. Every lint / typecheck / build / test / docs job installs with
  `uv sync --locked` and runs with `uv run`. Correctness of the per-job
  interpreter comes from two things together: `UV_PYTHON_DOWNLOADS=never` leaves
  each job only the Python shipped in its own image, and the venv cache key
  carries `${VERSION}` so a wrong-interpreter environment is never restored in
  the first place — an environment-provided interpreter *name* would not have
  overridden one. The docs jobs' editable-reinstall workaround is likewise
  replaced rather than simply unnecessary: `uv sync` installs the root through
  hatchling, and `[tool.uv] cache-keys` re-roots it when the commit or tag moves,
  so executed tutorial notebooks print the current version instead of a stale
  baked one.
  Developer commands are now `uv sync --extra …` /
  `uv run …` / `uv build` throughout the README and docs. The release publish
  job builds with `uv build` too. The PEP 517 build-environment pin is now set
  globally as `UV_BUILD_CONSTRAINT` rather than only on the release job, because
  installing the root through hatchling means *every* job resolves a build
  environment (uv resolves its own and does not read `PIP_CONSTRAINT`); #85's
  byte-identical recovery rebuilds still hold. `twine` and
  `check-wheel-contents` stay pip-installed and pinned, and `packaging` is now
  pinned explicitly wherever the inline release scripts import it. Poetry and
  `[tool.poetry]` are gone entirely.
- `README_DEV.md` now documents where dependencies are declared and which files
  are derived from which (#60): `pyproject.toml` extras are the source,
  `uv.lock` the lock of record, and `requirements.txt` a generated compliance
  projection.
- A generated `requirements.txt` is committed as a dependency-scanning input
  (#60). The DR-compliance component parses the checked-out tree and does not
  understand `uv.lock`, so deleting `poetry.lock` dropped its SBOM from 201
  packages to 0. The file is derived from `uv.lock`
  (`uv export --all-extras --no-emit-project`), carries hashes, excludes the
  project itself, and the `lint` job fails if the two disagree — so `uv.lock`
  stays the single source of truth and the scan cannot silently go stale.
  Verified in CI: Syft now catalogues 213 records / 201 unique packages, all
  attributed to `requirements.txt` and none to `uv.lock`, restoring the same
  201-package coverage the `poetry.lock` scan had. It is not an install path:
  use `uv sync` for development and `pip install datamaite` as a consumer.
- CI caching is fixed rather than removed (#60). A restored `.venv` had two
  failure modes: it silently overrode the requested interpreter (an
  environment-provided `UV_PYTHON` name is only a discovery preference), and it
  was never re-rooted, so `uv sync` kept a stale baked version that the docs jobs
  would publish. The venv cache key now carries the interpreter version
  (`venv-${CI_JOB_NAME}-py${VERSION}`) so a wrong-version environment cannot be
  restored, and `[tool.uv] cache-keys` re-roots the project when the commit or
  tag moves. uv's download cache is kept under a deliberately static key — the
  venv entries are fingerprinted on `uv.lock`, so a dependency change
  invalidates every job's environment at once, and the download cache is what
  lets those jobs rebuild offline instead of all hammering PyPI. Only one job
  writes it (`policy: pull` everywhere, `pull-push` on `lint`), so it is
  uploaded once per pipeline rather than eleven times.
- `datamaite.__version__` no longer re-derives from git via dunamai when the
  installed metadata reports the `0.0.0` fallback (#60), and `dunamai` is dropped
  from the `dev` extra. That path existed for `poetry install`, which registered
  the placeholder on every developer machine; on the uv path it cannot trigger (a
  tagless clone bakes `0.0.0.postN.devN+<sha>`, not `0.0.0`), it read git
  relative to the installed file — so a placeholder install inside an unrelated
  repository reported *that* repository's tag — and it ran a `git` subprocess at
  import time. Placeholder metadata is now reported as-is.
- Releases are tag-driven (#85): pushing an `X.Y.Z` tag runs validation,
  publishes to TestPyPI automatically with digest verification, gates PyPI
  behind one manual approval in the same pipeline, and creates the GitLab
  Release from this changelog's section for the tag. The package version is
  derived from the git tag (uv-dynamic-versioning); `[project].version` and the
  version-bump commit are gone, and the manual `RELEASE_TAG` web-form pipeline
  is retired. Release tags must be canonically spelled — leading zeros in any
  numeric component (`01.02.03`, `0.5.0-rc01`) are rejected so the published
  version can never differ from the tag.

### Removed

- Pixi (`pixi.toml`, its `.gitignore` block, and the `README_DEV.md` section,
  #89). It was an unverified duplicate of the dev toolchain; a conda-forge
  feedstock will replace it.

### Fixed

- Local and object-storage loaders now produce consistent results for malformed
  flat images and supported Flat MP4 codecs, including MPEG-2.
- Repeated IC and OD input access now returns independent image arrays,
  preventing caller mutations from affecting later reads.

## [0.4.1] - 2026-07-31

### Added

- Python 3.14 support (#82): `requires-python` widens to `<3.15` and CI tests
  the full suite on 3.14. Dependency floors now mirror wheel availability per
  interpreter (numpy 2.3.2+ and pydantic 2.12+ on 3.14; av 15.1+ on 3.14);
  OpenCV needs no split -- its abi3 wheels install on every supported version.

## [0.4.0] - 2026-07-28

### Added

- YOLO object-detection loader gains native `split`, `yaml_file`, and `ann_dir`
  options (no temporary symlink/YAML staging): `split` loads only the given
  split(s) (aliases like `"validation"` normalise); `yaml_file` points at an
  explicit `data.yaml` path; `ann_dir` overrides the label/annotation directory.
  Defaults preserve the previous whole-root behavior, and an unknown/absent
  split warns and returns an empty dataset (datamaite's loader contract) rather
  than raising. Each option fails *closed*: a split selection matching nothing
  loads nothing rather than widening back to every split; an explicit
  `yaml_file` is authoritative, so a missing file or dead image source yields an
  empty dataset instead of silently falling back to a root scan; and a flat
  `ann_dir` label contested by images from several splits is left unassigned
  rather than copied onto each. `ann_dir` also removes the need for a
  conventional `labels/` directory to exist, and mirrors the image's structure
  below the root (minus any `images` component) so equally-named images in
  different splits stay distinct. Relative paths in a nested `yaml_file`
  resolve against the YAML's own directory when it declares no `path:`,
  matching Ultralytics (#78).

### Fixed

- Hugging Face Vision loader/writer no longer lose `ClassLabel` names on
  round trips. The loader now decodes the int→name tables embedded in
  `metadata.parquet` feature schemas (top-level label columns and the OD
  `objects.categories` lists), and the OD writer resolves a detection carrying
  only `category_id` through the dataset taxonomy instead of writing the bare
  int — so HF → datamaite → HF preserves `ClassLabel(names=["cat", "dog"])`
  rather than degrading it to stringified ints. CSV/JSONL metadata files carry
  no name table, so integer labels loaded from those remain name-less (!75).
- YOLO image-classification loader: empty class directories (a class folder
  present on disk but containing no images) are now included in the taxonomy.
  Previously the taxonomy was derived only from classes that contained samples,
  so an empty class in one split shifted dense label indices relative to another
  split (or dropped the class entirely), misaligning labels across splits. This
  covers a split that holds only empty class directories, which was previously
  skipped by split discovery entirely (#81).

## [0.3.1] - 2026-07-24

### Added

- Native IC/OD datasets now implement the MAITE `FieldwiseDataset` protocol
  (`get_input`/`get_target`/`get_metadata`) in addition to `__getitem__`.
  `get_target` and `get_metadata` avoid decoding the image when the target and
  dimensions are known without it, so fieldwise consumers (e.g. dataeval and
  other MAITE tooling) can read targets/metadata without the image extra (#77).

- Object-detection MAITE datum metadata now surfaces the source-preserving
  per-image passthrough (`sample.metadata`) as flat top-level keys, plus
  `file_name`. For COCO this exposes the full `images[]` extras
  (`license`/`date_captured`/`flickr_url`/`coco_url`/...) that MAITE metadata
  consumers (e.g. dataeval bias factors) read; YOLO/VisDrone provenance is
  surfaced the same way. The typed `id`/`height`/`width` keys always win over
  any same-named passthrough value, and a bare sample still yields exactly
  `{id, height, width}` (#79).
- Object-detection MAITE datum metadata now surfaces per-box source attributes
  as flat lists index-aligned to the target boxes, so metadata consumers
  (dataeval, which expands list-valued datum-metadata keys into per-object bias
  factors) can read them. This surfaces VisDrone `truncation`/`occlusion`/
  `visdrone_score` and other entries that detection records retain in their
  attributes. `target.scores` still carries ground-truth confidence; the raw
  VisDrone score stays a distinct `visdrone_score` factor (#80).

### Fixed

- PEP 561 `py.typed` marker: `datamaite` now ships a `py.typed` file in the
  wheel and sdist, declaring the package as typed. Without the marker the
  package was treated as untyped under PEP 561, so `py.typed` consumers (e.g. a
  `pyright --verifytypes` run in `dataeval_flow`) could not use `datamaite`'s
  inline annotations and resolved public types like `ImageClassificationDataset`
  / `ObjectDetectionDataset` to `Unknown` (#83).

## [0.3.0] - 2026-07-23

### Added

- VisDrone Static-Images writers (IR-3.2-S-7): `write(dataset,
  output_format="visdrone")` serialises still-image object-detection and
  image-classification datasets to official `VisDrone2019-DET-<split>/`
  roots (`images/` + eight-field `annotations/*.txt`), with the
  detection/classification selection keyed on the dataset task. Class ids
  resolve through the shared fixed-taxonomy machinery (`class_map` option,
  aggregated #55 warnings); the static loaders now preserve
  `visdrone_category_id` in attributes so VisDrone-to-VisDrone round-trips
  are warning-free (#9).
- Flat-folder still-image loader (IR-3.2-S-1):
  `load_od(root, dataset_format="flat_images")` reads a flat directory of
  label-free `.jpg`/`.png`/`.tif` images as an unlabeled
  object-detection dataset (zero detections, no taxonomy). Explicit opt-in
  only — a bare folder of images is never autodetected. Images keep the
  lazy OpenCV decode (`datamaite[od]`). SafeTensors ingest, also named by
  IR-3.2-S-1, is deferred pending a program-standards change (#74) (#2).
- Hugging Face Vision still-image format (IR-3.2-S-2 loader + IR-3.2-S-6
  writer): `load_ic(root, dataset_format="huggingface_vision")` reads the
  ImageFolder classification convention (class folders, split folders, or
  `metadata.csv`/`metadata.jsonl` with `label`), and
  `load_od(root, dataset_format="huggingface_vision")` reads the
  object-detection convention (metadata `objects` column of parallel
  `bbox`/`categories` lists). `write(dataset,
  output_format="huggingface_vision")` mirrors both back out, with the
  detection/classification selection keyed on the dataset task (#3, #8).

### Fixed

- VisDrone still images: write -> reload is no longer lossy. The static
  loader reads `.tif`/`.tiff` images (the writer copies images verbatim, so
  a `.tif` source — e.g. arriving via `flat_images` — previously produced a
  root that reloaded as zero samples; suffixes the loader cannot read are
  now skipped with a warning at write time instead of silently vanishing on
  reload). The loader infers the official `test-dev`/`test-challenge`
  splits from split-root names instead of collapsing them onto `test`, so
  writer-emitted split roots round-trip their split identity. The writers
  no longer write a generic `category_id` 0 as VisDrone category 0
  ("ignored regions", score 0, excluded from evaluation) — such rows are
  dropped with an aggregated warning pointing at `class_map=` (#55
  provenance rules). The IC writer no longer copies an image whose
  annotation rows all drop, so an emitted root never contains images
  without annotation files (#9).

- Hugging Face Vision: the IC writer now preserves class-folder names with
  spaces/unicode/punctuation (e.g. `traffic light`, `café`) instead of skipping
  those samples, keeping write->reload label identity. The IC/OD loaders order
  integer category ids numerically (not lexically) and preserve original integer
  ids rather than re-indexing them; a metadata file no longer fabricates a label
  from a file_name's parent directory; and class folders literally named
  `train`/`test`/`val` are no longer mistaken for split directories (#3, #8).

- Hugging Face Vision: the OD writer now places `metadata.jsonl`/`.csv`
  *inside* each split directory (`train/metadata.jsonl`,
  `data/metadata.jsonl`) with directory-relative `file_name`s instead of one
  root-level file: `datasets.load_dataset("imagefolder", ...)` only
  associates metadata files within a split's directory tree, so the
  root-level file silently lost the `objects` column on the Hugging Face
  side (verified against `datasets` 5.x). The OD loader correspondingly
  scans all first-level directories (not just split-named ones) for
  metadata files; root-level metadata files remain supported for reading
  (#3, #8).

- Hugging Face Vision: custom split names can no longer break round-trips —
  the writers only emit ImageFolder-recognized split directories
  (`train`/`validation`/`test`; aliases such as `val`/`dev`/`eval` normalise,
  unknown split *options* raise, unknown *sample* splits fall back to the
  default split with a warning), since a directory like `holdout/` would
  reload as a class folder (IC) or lose its split (OD). The loaders now
  recognize the full Hugging Face split keyword set (`dev`, `testing`,
  `eval`, `evaluation`). The OD writer preserves category *names* in
  `objects.categories` when detections carry them (reloads keep `"person"`
  instead of a bare id; the numeric-id drop is declared in
  `lossy_without`). Docs now scope the format as the local
  ImageFolder-compatible layout (not general `datasets`/Hub support) and mark
  CSV OD metadata (JSON-encoded `objects`) as a datamaite extension; an
  optional test module verifies writer output loads with the real
  `datasets.load_dataset("imagefolder", ...)` when `datasets` is installed
  (#3, #8).

## [0.2.2] - 2026-07-16

### Added

- VisDrone Static-Images loaders (IR-3.2-S-3): object detection
  (`load_od(root, dataset_format="visdrone")`) reads the official
  VisDrone-DET layout (`images/` + eight-field `annotations/*.txt`), and
  image classification (`load_ic(root, dataset_format="visdrone")`) derives
  one classification sample per labeled box (the object crop, labeled by its
  VisDrone category) from the same on-disk layout (#4).
- Cloud object storage support for HMIE: dataset roots can be `s3://`,
  `gs://`, or `az://` URLs with the matching extra installed
  (`datamaite[aws]`, `[gcs]`, `[azure]`, or `[cloud]` for all three).
  Cloud roots are HMIE-only; other format loaders raise a clear error on a
  cloud URL. Video integrity checks over cloud data additionally need the
  `fmv` extra — without it they are skipped with a `video_dependency`
  warning.
- MOTChallenge/VisDrone writers warn (aggregated, once per write) when
  falling back from generic `category_id` values to their fixed class
  tables, and accept an explicit `class_map=` option; categories missing
  from `class_map` are dropped with an aggregated warning (#55).
- Python 3.13 support (`requires-python = ">=3.10,<3.14"`), tested in CI
  alongside 3.10/3.11/3.12.

### Changed

- **Breaking:** `write()`/`convert()` now refuse a non-empty destination by
  default (`mode="error"`). Pass `mode="replace"` to clear the destination
  first or `mode="append"` for the previous write-into behavior (#55).

## [0.2.1] - 2026-06-30

### Added

- Object-detection and image-classification formats via task-aware registries: a
  COCO object-detection loader and writer (`load_od(..., dataset_format="coco")`,
  `write(..., output_format="coco")`) and a YOLO/Ultralytics image-classification
  loader and writer (`load_ic(..., dataset_format="yolo")`). A single
  `DatasetFormat` can now back more than one task, dispatched by `(task, format)`.
- YOLO/Ultralytics object-detection loader and writer
  (`load_od(..., dataset_format="yolo")`, `write(..., output_format="yolo")`) with
  standard `images/<split>` + `labels/<split>` and `<split>/images` +
  `<split>/labels` layouts, `data.yaml` discovery, and `load → write → load`
  round-tripping (boxes are clipped to the image on write).
- `datamaite.load_vc(root, dataset_format=…)`: a task-first public entry point
  for video classification, the analogue of `load_mot`. It pins the return type
  to `VideoClassificationDataset` and raises `TypeError` if the resolved format
  produces a different task's dataset. Defaults to
  `dataset_format="huggingface_video_classification"`.
- Hugging Face VideoFolder-style video-classification writer, completing the
  `load → write` round trip for the `VideoClassificationDataset` model.

### Changed

- **Breaking:** the package, distribution, and CLI have been renamed from
  `databridge` to `datamaite`. Update imports (`import datamaite`), the console
  entry point (`datamaite validate …`), and the dependency name; there is no
  `databridge` compatibility shim.
- **Breaking:** `load_huggingface_video_classification` is no longer part of the
  public `datamaite` API. Use the task-first `load_vc(...)` instead (the
  format-specific helper lives on internally in
  `datamaite._formats.huggingface_video_classification.loader`). This makes the
  public loader surface a consistent rule — generic `load` plus one
  `load_<task>` per task (`load_mot`, `load_od`, `load_ic`, `load_vc`) —
  matching how the per-format MOT `load_<format>` helpers were already made
  internal.
- **Breaking:** `load_yolo_image_classification` is no longer part of the public
  `datamaite` API. Use `load_ic(..., dataset_format="yolo")` instead.
- `datamaite.load` (and task-first loaders like `load_mot` / `load_vc`) now fail
  fast on a bad dataset root: a nonexistent path raises `FileNotFoundError` and
  a non-directory path raises
  `NotADirectoryError`, instead of silently returning an empty dataset. A root
  that exists but yields no loadable items still returns an empty dataset, now
  with a `WARNING` so an empty result (e.g. wrong format or wrong subdirectory)
  is never silent.
- `datamaite.load(..., dataset_format=None)` now raises on ambiguous sniff
  matches instead of picking the first registered loader, so multi-task formats
  like YOLO cannot be silently autodetected as the wrong task.
- `datamaite.write` (and `convert`, which forwards to it) now return ``None``
  by default and only return the ``list[Path]`` of files written when called
  with ``verbose=True``. The full list is one path per frame image, which
  floods interactive/REPL output; the file list is now opt-in. Side effects
  (the files written) are unchanged.
- Optional dependencies are declared once via PEP 621
  `[project.optional-dependencies]` instead of duplicated Poetry dependency
  groups, so the extras stay in sync across Poetry, uv, and pip.

### Fixed

- Corrected stale optional-dependency references (e.g. `datamaite[video]`) so
  installs resolve to the current task-oriented extras (`datamaite[fmv]`,
  `datamaite[all]`, …).

### Documentation

- Added a Sphinx documentation build (`docs/`).

## [0.2.0] - 2026-06-16

### Added

- Neutral in-memory dataset model (`datamaite.model`): `Dataset` /
  `VideoSequence` / `BoxAnnotation` form the format-agnostic hub that
  every loader produces and every converter will consume, so any loader
  can feed any output format (N-to-M bridge).
- Loader architecture (`datamaite.loaders`): a `Loader` base class
  defines the input-side contract, `register_loader` is the extension
  point, and `datamaite.load(root, dataset_format=…)` dispatches across
  registered formats (with a `sniff`-based autodetection hook). `HmieLoader`
  is the reference implementation; adding a format is additive (subclass +
  register). See the "Loader architecture" section in `docs/architecture.md`.
- HMIE dataloader (`datamaite.load_mot(..., dataset_format="hmie")`):
  loads an HMIE/Scale dataset into the neutral `BoxTrackDataset` model
  (`VideoSequence` / `BoxAnnotation`
  records with a dataset-wide ontology-URI → category-id map). Reuses the
  existing discovery + Scale-schema layers instead of the hard-coded
  notebook walk; supports `annotation_dir` / `video_dir` overrides for
  flat layouts and an opt-in `require_video` mode that reads true frame
  counts via the `fmv` or `all` extra.
- Writer architecture (`datamaite.writers`): a `Writer` base class defines
  the output-side contract (`BoxTrackDataset` → `list[Path]`), `register_writer`
  is the extension point, and `datamaite.write(ds, dest, output_format=…)`
  dispatches across registered formats. `datamaite.conversion.convert` pairs a
  loader and a writer for end-to-end on-disk → on-disk conversion. See the
  "Writer architecture" section in `docs/architecture.md`.
- HMIE writer (`HmieWriter`): the reference writer that serialises a
  `BoxTrackDataset` back to the HMIE on-disk layout. With the HMIE loader it
  closes a `load → write → load` round trip that recovers the same
  box/category content, proving the writer architecture and that
  `BoxTrackDataset` is a lossless hub.
- Flat-folder MP4 loader
  (`datamaite.load_mot(..., dataset_format="flat_mp4")`, IR-3.3-S-1):
  loads immediate `.mp4` children encoded as H.264 or MPEG-2 into video-backed
  `VideoSequence` records with media metadata and no annotations.
- MOTChallenge loader and writer (`dataset_format="motchallenge"` /
  `MotChallengeWriter`).
- TAO (Tracking Any Object) loader and writer (`dataset_format="tao"` /
  `TaoWriter`); video-backed TAO writes need the `datamaite[fmv]` or
  `datamaite[all]` extra.
- VisDrone video loader and writer (`dataset_format="visdrone"` /
  `VisDroneVideoWriter`).
- Hugging Face VideoFolder-style video-classification loader
  (`HuggingFaceVideoClassificationLoader` /
  `load_huggingface_video_classification`) into the
  `VideoClassificationDataset` model.
- Task / IC / OD foundation: `Task` taxonomy, source-preserving `Taxonomy` /
  `CategoryEntry` (`datamaite.taxonomy`), and canonical `xywh` bbox +
  conversions (`datamaite.geometry`).
- MAITE interoperability (`datamaite.maite`, optional `datamaite[maite]`
  extra): `BoxTrackDataset` conforms to the MAITE MOT protocol structurally;
  `load_mot` returns a MAITE-indexable dataset and `with_mot_options`
  configures the view.

### Changed

- Task-first loader API: `load_mot(root, dataset_format=…)` replaces the
  per-format `load_*` public functions.
- Format loaders/writers reorganised into per-format `datamaite._formats`
  packages.
- Skipped video checks are reported as `SKIPPED` instead of `PASS`.
- Validator notebook exposes the multi-dataset (collection) HTML report.
- `license` set to `Apache-2.0`, replacing the `LicenseRef-TBD` placeholder.

### Fixed

- Batch-level `scale/` discovery now **merges per batch** with the
  snippet-centric pass instead of being an all-or-nothing `root/scale`
  fallback, so per-batch `scale/` under a multi-batch parent and trees mixing
  both layouts are fully discovered. `SnippetPair` carries a `snippet_dir` so
  `snippet_count` no longer collapses centralized-`scale/` annotations onto
  the batch root; non-annotation JSON in a `scale/` dir is skipped; and
  `match_annotation_to_video` returns an orphan instead of guessing when two
  videos share a basename.
- Frame-key mapping snaps to a near integer before flooring (fixes a
  floating-point off-by-one on rates like 29.97/14.985); relative
  `annotation_dir`/`video_dir` overrides resolve against `root` not the CWD;
  non-finite bbox coordinates and NaN/Inf/non-positive fps & duration are
  rejected.

## [0.1.0] - 2026-05-20

### Added

- Initial `datamaite` package scaffold (pyproject, Poetry primary, uv/pixi
  alternatives, hatchling build backend with hatch-vcs versioning).
- GitLab CI pipeline: lint (pre-commit), typecheck (pyright), build (uv build),
  test matrix (Python 3.10 / 3.11 / 3.12 with 90% coverage gate), dr-compliance.
- HMIE / Scale Video Playback dataset validator (`datamaite validate <path>`):
  - Snippet-centric folder-structure discovery for the CDAO SUNet layout.
  - FMV integrity checks (open, frame count, resolution, first/mid/last frame,
    FPS, flat-frame detection) using OpenCV.
  - Annotation coverage checks (orphan annotations, orphan videos).
  - Scale schema conformance via Pydantic models derived from the Scale
    Video Playback reference PDF; handles both full-envelope and
    unwrapped annotation formats.
  - Consistency checks across annotation + video (FPS agreement, frame
    bounds, bbox bounds within image dimensions).
  - Parallel per-pair validation via `ProcessPoolExecutor` with
    `--workers` tuning and main-process cache lookup.
- `docs/schemas/scale-video-playback-v1.schema.json`: machine-readable
  JSON Schema of the Scale Video Playback annotation format.
- SQLite-backed validation cache (`ValidationCache`):
  - Per-file fingerprints (SHA-256 of first 1 MB + size + mtime).
  - WAL journal mode with batched commits (50 writes per flush).
  - `--no-cache` and `--clean` CLI flags; cache hit/miss reporting.
  - Per-user cache at `~/.cache/datamaite/validation.db`.
- CLI dashboard output:
  - 4-check status grid (Folder structure, FMV integrity, Annotation
    coverage, Scale spec compliance) with PASS / WARN / FAIL / N/A states.
  - Multi-batch table view when the path contains sibling batch
    directories; per-batch status indicators and totals.
  - Progress indicators on TTY (pair counts, phase status messages).
  - `--quiet`, `--verbose`, `--debug` modes; `NO_COLOR` env support.
- Output formats:
  - Text summary (default, and `.txt` via `-o`).
  - JSON (`--json` / `.json` extension).
  - JSONL (`--jsonl`) for streaming to `jq` / `grep`.
  - Self-contained HTML report (`.html` extension or default `-o` with
    no filename): inline CSS/JS, no external dependencies, interactive
    dashboard, light/dark theme, search/filter, lazy rendering, print-
    ready, WCAG AA contrast.
- Multi-batch HTML report: aggregated view + clickable batch table that
  swaps to per-batch detail; deep-linkable via `#batch=<name>` URL hash.
- Finding cap (`--max-findings-per-check`) to bound memory on
  pathological datasets; `finding_counts` stays accurate under caps.

### Documentation

- `README.md`: install / quick-start with Poetry.
- `README_DEV.md`: uv and pixi alternatives for contributors.

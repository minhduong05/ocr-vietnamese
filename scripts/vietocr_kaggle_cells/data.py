DOMAINS = ("vi", "en", "meta", "random")
IMAGE_FOLDERS = {"vi_00", "vi_01", "en_00", "en_01", "meta", "random"}


def choose(paths, setting):
    unique = list(dict.fromkeys(paths))
    if len(unique) != 1:
        raise FileNotFoundError(f"Điền {setting} trong cấu hình. Tìm thấy {len(unique)}: {unique[:8]}")
    return unique[0]


def discover_inputs():
    splits, archives, image_roots = [], [], []
    for directory, folders, files in os.walk(INPUT_ROOT):
        root = Path(directory)
        if "vocab_stage1.json" in files and "train.txt" in files:
            splits.append(root)
        if "ocr_dataset.zip" in files:
            archives.append(root / "ocr_dataset.zip")
        if IMAGE_FOLDERS.issubset(folders):
            image_roots.append(root)
            # The image directories contain many files. Keep searching their siblings for splits.
            folders[:] = [name for name in folders if name not in IMAGE_FOLDERS]
    return sorted(splits), sorted(archives or image_roots)


def sha_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


if SPLIT_DIR is None or IMAGE_SOURCE is None:
    split_candidates, image_candidates = discover_inputs()
    if SPLIT_DIR is None:
        SPLIT_DIR = choose(split_candidates, "SPLIT_DIR")
    if IMAGE_SOURCE is None:
        IMAGE_SOURCE = choose(image_candidates, "IMAGE_SOURCE")

print("Split:", SPLIT_DIR, "| Ảnh:", IMAGE_SOURCE)
SPLIT_FILES = ["data_card.json", "vocab_stage1.json", "train.txt", "val.txt",
               *(f"val_{domain}.txt" for domain in DOMAINS), "test_all_printed.txt", "test_unseen.txt",
               *(f"test_{domain}.txt" for domain in DOMAINS)]
missing_files = [name for name in SPLIT_FILES if not (SPLIT_DIR / name).is_file()]
if missing_files:
    raise FileNotFoundError(f"Thiếu tệp Stage 1 trong {SPLIT_DIR}: {', '.join(missing_files)}")

with (SPLIT_DIR / "vocab_stage1.json").open(encoding="utf-8") as stream:
    vocab_data = json.load(stream)
vocab_config = vocab_data["seq2seq"]
VOCAB = vocab_config["vocab"]
PAD, BOS, EOS = (vocab_config[key] for key in ("pad_idx", "sos_idx", "eos_idx"))
CHAR_IDS = {char: idx for idx, char in enumerate(VOCAB) if idx not in {PAD, BOS, EOS}}
assert len({PAD, BOS, EOS}) == 3 and all(len(char) == 1 for char in CHAR_IDS)
assert len(CHAR_IDS) + 3 == len(VOCAB)
if EXPERIMENT == "aux_ctc":
    ctc_vocab = vocab_data["ctc"]["vocab"]
    CTC_BLANK = vocab_data["ctc"]["blank_idx"]
    ctc_ids = {char: index for index, char in enumerate(ctc_vocab) if index != CTC_BLANK}
    assert 0 <= CTC_BLANK < len(ctc_vocab) and set(ctc_ids) == set(CHAR_IDS)
    SEQ_TO_CTC = torch.tensor([ctc_ids.get(char, CTC_BLANK) for char in VOCAB], dtype=torch.long)
    MODEL_ARGS["ctc_classes"] = len(ctc_vocab)
with (SPLIT_DIR / "data_card.json").open(encoding="utf-8") as stream:
    DATA_CARD = json.load(stream)


def read_tsv(name):
    rows = {}
    with (SPLIT_DIR / name).open(encoding="utf-8-sig") as stream:
        for line_number, line in enumerate(stream, 1):
            relative, sep, text = line.rstrip("\r\n").partition("\t")
            path = PurePosixPath(relative)
            if (not sep or not text or path.is_absolute() or ".." in path.parts
                    or "\\" in relative or not path.parts or "\t" in text
                    or relative in rows or any(char not in CHAR_IDS for char in text)):
                raise ValueError(f"Dòng TSV không hợp lệ tại {name}:{line_number}")
            rows[relative] = text
    if not rows:
        raise ValueError(f"Split rỗng: {name}")
    return rows


def domain_rows(prefix, whole, limit=0):
    result = []
    known = set()
    for idx, domain in enumerate(DOMAINS):
        rows = read_tsv(f"{prefix}_{domain}.txt")
        if known.intersection(rows) or any(whole.get(path) != text for path, text in rows.items()):
            raise ValueError(f"Split {prefix}_{domain} khác tập tổng hoặc trùng ảnh.")
        known.update(rows)
        items = list(rows.items())
        if 0 < limit < len(items):
            items = random.Random(SEED + idx).sample(items, limit)
        result.extend((path, text, domain) for path, text in items)
    if known != whole.keys():
        raise ValueError(f"Tập tổng {prefix} khác hợp bốn miền.")
    return result


def read_test_split():
    all_test = read_tsv("test_all_printed.txt")
    rows = domain_rows("test", all_test)
    unseen = read_tsv("test_unseen.txt")
    if (len(rows) != DATA_CARD["counts"]["test"]
            or len(unseen) != DATA_CARD["counts"].get("test_unseen", len(unseen))
            or any(all_test.get(path) != text for path, text in unseen.items())):
        raise ValueError("Tập test khác data card hoặc test_unseen khác tập test tổng.")
    return rows, set(unseen)


if MODE == "test":
    TEST_ROWS, UNSEEN = read_test_split()
    REFERENCE_PATH = TEST_ROWS[0][0]
    REQUIRED_IMAGE_PATHS = {path for path, _, _ in TEST_ROWS}
else:
    train_map = read_tsv("train.txt")
    full_val = read_tsv("val.txt")
    if (len(train_map) != DATA_CARD["counts"]["train"] or len(full_val) != DATA_CARD["counts"]["val"]
            or train_map.keys() & full_val.keys()):
        raise ValueError("Sai số lượng theo data card hoặc train và validation trùng ảnh.")
    TRAIN_ROWS = [(path, text, "") for path, text in train_map.items()]
    VAL_ROWS = domain_rows("val", full_val, VAL_PER_DOMAIN)
    REFERENCE_PATH = TRAIN_ROWS[0][0]
    REQUIRED_IMAGE_PATHS = train_map.keys() | full_val.keys()
    del train_map, full_val
    print("Train:", len(TRAIN_ROWS), "| Validation mỗi epoch:", len(VAL_ROWS))
    if MODE == "check":
        check_test_rows, _ = read_test_split()
        test_paths = {path for path, _, _ in check_test_rows}
        if REQUIRED_IMAGE_PATHS & test_paths:
            raise ValueError("Train hoặc validation trùng ảnh với test.")
        REQUIRED_IMAGE_PATHS.update(test_paths)
        del check_test_rows, test_paths

SPLIT_HASHES = {name: sha_file(SPLIT_DIR / name) for name in SPLIT_FILES}


def find_missing_in_tree(root, paths):
    by_folder = {}
    for path in paths:
        folder, _, name = path.rpartition("/")
        by_folder.setdefault(folder, set()).add(name)
    missing = []
    for folder, expected in by_folder.items():
        directory = root / folder
        if directory.is_dir():
            with os.scandir(directory) as entries:
                present = {entry.name for entry in entries if entry.name in expected and entry.is_file()}
            expected.difference_update(present)
        missing.extend(str(PurePosixPath(folder) / name) for name in expected)
    return missing


def inspect_archive(path, relative, paths):
    try:
        with zipfile.ZipFile(path) as zipped:
            members = {info.filename for info in zipped.infolist() if not info.is_dir()}
    except zipfile.BadZipFile as exc:
        raise ValueError(f"ZIP ảnh không hợp lệ hoặc upload chưa đủ: {path}") from exc
    prefixes = sorted(name[:-len(relative)] for name in members
                      if name == relative or name.endswith("/" + relative))
    if len(prefixes) != 1:
        raise ValueError(f"Không xác định được một gốc ảnh chứa {relative} trong {path}. "
                         "Hãy dùng ZIP ảnh gốc của Stage 1.")
    prefix = prefixes[0]
    return prefix, [rel for rel in paths if prefix + rel not in members]


def stage_archive(path):
    if not COPY_ZIP_TO_SCRATCH:
        return path
    SCRATCH.mkdir(parents=True, exist_ok=True)
    stamp = path.stat()
    cache_key = hashlib.sha256(
        f"{path.resolve()}|{stamp.st_size}|{stamp.st_mtime_ns}".encode()
    ).hexdigest()[:16]
    local_zip = SCRATCH / f"{cache_key}.zip"
    if local_zip.is_file() and local_zip.stat().st_size == stamp.st_size:
        return local_zip
    if shutil.disk_usage(SCRATCH).free < stamp.st_size + 256 * 2**20:
        print("SSD tạm thiếu chỗ, sẽ đọc trực tiếp archive trong Kaggle Input.")
        return path
    print("Đang sao chép archive sang SSD tạm...")
    temporary = local_zip.with_suffix(".partial")
    shutil.copyfile(path, temporary)
    temporary.replace(local_zip)
    return local_zip


if IMAGE_SOURCE.is_dir():
    ARCHIVE, ARCHIVE_PREFIX = None, ""
    missing_images = find_missing_in_tree(IMAGE_SOURCE, REQUIRED_IMAGE_PATHS)
elif IMAGE_SOURCE.is_file():
    ARCHIVE_PREFIX, missing_images = inspect_archive(IMAGE_SOURCE, REFERENCE_PATH, REQUIRED_IMAGE_PATHS)
    ARCHIVE = IMAGE_SOURCE if MODE == "check" or missing_images else stage_archive(IMAGE_SOURCE)
else:
    raise FileNotFoundError(IMAGE_SOURCE)
if missing_images:
    raise FileNotFoundError(f"Thiếu {len(missing_images):,} đường dẫn ảnh dưới IMAGE_SOURCE {IMAGE_SOURCE}. "
                            f"Ví dụ: {sorted(missing_images)[:5]}")
print(f"Đã kiểm tra {len(REQUIRED_IMAGE_PATHS):,} đường dẫn ảnh và SHA-256 của {len(SPLIT_HASHES)} tệp split.")


def resize_stage1(image, max_width):
    image = image.convert("L")
    width, height = image.size
    width = min(max_width, max(IMAGE_STRIDE, round(width * IMAGE_HEIGHT / height)))
    if image.size != (width, IMAGE_HEIGHT):
        image = image.resize((width, IMAGE_HEIGHT), Image.Resampling.BILINEAR)
    return np.asarray(image)


class LineDataset(Dataset):
    def __init__(self, rows, max_width):
        self.rows = rows
        self.lengths = [len(text) for _, text, _ in rows]
        self.max_width = max_width
        self.reader = None

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        path, text, domain = self.rows[idx]
        if ARCHIVE is None:
            stream = (IMAGE_SOURCE / path).open("rb")
        else:
            if self.reader is None:
                self.reader = zipfile.ZipFile(ARCHIVE)
            stream = self.reader.open(ARCHIVE_PREFIX + path)
        with stream, Image.open(stream) as image:
            pixels = resize_stage1(image, self.max_width)
        return pixels, [CHAR_IDS[char] for char in text], path, text, domain


class BucketBatches(Sampler):
    def __init__(self, lengths, size, shuffle):
        self.lengths, self.size, self.shuffle = lengths, size, shuffle
        self.epoch, self.start = 1, 0

    def __len__(self):
        return math.ceil(len(self.lengths) / self.size) - self.start

    def __iter__(self):
        rng = random.Random(SEED + self.epoch)
        indices = list(range(len(self.lengths)))
        if self.shuffle:
            rng.shuffle(indices)
        group_size = self.size * 48 if self.shuffle else max(1, len(indices))
        batches = []
        for offset in range(0, len(indices), group_size):
            group = sorted(indices[offset:offset + group_size], key=self.lengths.__getitem__)
            batches.extend(group[i:i + self.size] for i in range(0, len(group), self.size))
        if self.shuffle:
            rng.shuffle(batches)
        yield from batches[self.start:]


def collate_lines(rows):
    widths = [image.shape[1] for image, *_ in rows]
    padded_width = math.ceil(max(widths) / IMAGE_STRIDE) * IMAGE_STRIDE
    pixels = np.full((len(rows), 1, IMAGE_HEIGHT, padded_width), 255, dtype=np.uint8)
    positions = max(len(ids) for _, ids, *_ in rows) + 1
    dec_in = torch.full((len(rows), positions), PAD, dtype=torch.long)
    target = torch.full_like(dec_in, PAD)
    refs = []
    for idx, (image, ids, path, ref, domain) in enumerate(rows):
        pixels[idx, 0, :, :widths[idx]] = image
        dec_in[idx, :len(ids) + 1] = torch.tensor([BOS, *ids], dtype=torch.long)
        target[idx, :len(ids) + 1] = torch.tensor([*ids, EOS], dtype=torch.long)
        refs.append((path, ref, domain))
    return torch.from_numpy(pixels), torch.tensor(widths), dec_in, target, refs


def make_loader(dataset, batch_size, shuffle, workers):
    sampler = BucketBatches(dataset.lengths, batch_size, shuffle)
    loader = DataLoader(dataset, batch_sampler=sampler, collate_fn=collate_lines, num_workers=workers,
                        pin_memory=True, persistent_workers=bool(workers),
                        generator=torch.Generator().manual_seed(SEED),
                        **({"prefetch_factor": 1} if workers else {}))
    return loader, sampler

import argparse
import pathlib
import shutil
import tempfile
import zipfile

import requests
import tqdm

# https://www.biblesupersearch.com/bible-downloads/
BIBLE_ZIP_FILE_URL = (
    "https://downloads.biblesupersearch.com/bibles/text/bibles_text_6.0.zip"
)
BIBLE_TEXT_FILE_MAPPING = {
    "AR-Arabic/svd.txt": "ar.txt",
    "DE-German/luther_1912.txt": "de.txt",
    "EN-English/asv.txt": "en.txt",
    "FR-French/epee.txt": "fr.txt",
    "JA-Japanese/kougo.txt": "ja.txt",
    "KO-Korean/korean.txt": "ko.txt",
    "VI-Vietnamese/cadman.txt": "vi.txt",
    "ZH-Chinese/ckjv_sds.txt": "zh.txt",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output-dir",
        "-o",
        type=pathlib.Path,
        default=pathlib.Path(__file__).parent / "outputs" / "bibles",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryFile(suffix=".zip") as tmp_file:
        with requests.get(BIBLE_ZIP_FILE_URL, stream=True, timeout=60) as response:
            response.raise_for_status()

            for chunk in response.iter_content(1024 * 1024):
                tmp_file.write(chunk)

        tmp_file.seek(0)

        with zipfile.ZipFile(tmp_file, "r") as zip_file:
            for src_path, dest_filename in tqdm.tqdm(BIBLE_TEXT_FILE_MAPPING.items()):
                with (
                    zip_file.open(src_path) as src_file,
                    (args.output_dir / dest_filename).open("wb") as dest_file,
                ):
                    shutil.copyfileobj(src_file, dest_file)


if __name__ == "__main__":
    main()

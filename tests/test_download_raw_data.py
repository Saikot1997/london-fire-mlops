import pytest
import tempfile
import pathlib
from unittest import mock
from src.data.download_raw_data import download_raw_data


@mock.patch("urllib.request.urlretrieve")
@mock.patch("zipfile.ZipFile.extractall")
@mock.patch("zipfile.ZipFile.__init__", return_value=None)
def test_main_creates_raw_dir_and_downloads(zip_init_mock, extract_mock, urlretrieve_mock):
    with tempfile.TemporaryDirectory() as tempdir:
        fake_script = pathlib.Path(tempdir) / "src" / "data" / "download_raw_data.py"
        fake_script.parent.mkdir(parents=True, exist_ok=True)
        fake_script.write_text("")

        # Patch resolve to redirect the path logic inside the script
        with mock.patch("pathlib.Path.resolve", return_value=fake_script):
            # Pre-create fake downloaded zip file
            raw_dir = pathlib.Path(tempdir) / "data" / "raw"
            raw_dir.mkdir(parents=True, exist_ok=True)
            dummy_zip = raw_dir / "ml-latest-small.zip"
            dummy_zip.touch()  # this creates an empty file

            download_raw_data()

            assert raw_dir.exists()
            urlretrieve_mock.assert_called_once()

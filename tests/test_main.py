"""Testes da CLI (main.py) usando um registro salvo em .npz."""
import numpy as np
import pytest

import main
from src.common.io import load_image
from tools.make_synthetic import make_synthetic, make_world, save_synthetic


@pytest.fixture(scope="module")
def reg_path(tmp_path_factory):
    out = tmp_path_factory.mktemp("syn")
    ds = make_synthetic(make_world(300, 800, seed=31), n=3, seed=31, gains=True)
    return save_synthetic(ds, out)


def test_cli_with_registration(reg_path, tmp_path, capsys):
    out = tmp_path / "pano.png"
    main.main(["--registration", str(reg_path), "--blend", "linear", "--out", str(out)])
    img = load_image(out)
    assert img.ndim == 3 and img.shape[1] > img.shape[0] and img.min() > 0
    printed = capsys.readouterr().out
    assert "warp" in printed and "blend" in printed            # tempos por etapa


def test_cli_no_crop_no_gain(reg_path, tmp_path):
    out = tmp_path / "pano.png"
    main.main(["--registration", str(reg_path), "--blend", "none", "--no-gain", "--no-crop",
               "--out", str(out)])
    assert load_image(out).min() == 0.0                         # bordas pretas sem crop


def test_cli_requires_input():
    with pytest.raises(SystemExit):
        main.main([])

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from mri2tet import cli


def test_default_output_path_removes_nifti_suffix():
    assert cli._default_output_path(Path("segmentation.nii.gz")) == Path(
        "segmentation.vtu"
    )
    assert cli._default_output_path(Path("segmentation.nii")) == Path(
        "segmentation.vtu"
    )
    assert cli._default_output_path(Path("segmentation.mgz")) == Path(
        "segmentation.vtu"
    )
    assert cli._default_output_path(Path("segmentation.mgh")) == Path(
        "segmentation.vtu"
    )


def test_main_loads_image_and_writes_labelled_vtu(monkeypatch, capsys):
    image = object()
    mesh = SimpleNamespace(
        vertices=np.zeros((4, 3), dtype=np.float32),
        tetrahedra=np.array([[0, 1, 2, 3]], dtype=np.uint32),
        labels=np.array([7], dtype=np.int32),
    )
    loaded = []
    meshed = []
    written = []
    monkeypatch.setattr(cli.nib, "load", lambda path: loaded.append(path) or image)
    monkeypatch.setattr(
        cli,
        "tetrahedralize",
        lambda *args, **kwargs: meshed.append((args, kwargs)) or mesh,
    )
    monkeypatch.setattr(
        cli.meshio,
        "write",
        lambda path, data, file_format: written.append((path, data, file_format)),
    )

    assert cli.main(
        [
            "segmentation.nii.gz",
            "--tetrahedra-size",
            "0.5",
            "--distance",
            "1.0",
            "--smoothing-sigma",
            "0.8",
        ]
    ) == 0

    assert loaded == ["segmentation.nii.gz"]
    assert meshed == [
        (
            (image,),
            {"tetrahedra_size": 0.5, "distance": 1.0, "smoothing_sigma": 0.8},
        )
    ]
    assert len(written) == 1
    output_path, written_mesh, file_format = written[0]
    assert output_path == Path("segmentation.vtu")
    assert file_format == "vtu"
    assert written_mesh.cells[0].type == "tetra"
    np.testing.assert_array_equal(written_mesh.cell_data["label"][0], [7])


def test_main_accepts_explicit_output_path(monkeypatch):
    mesh = SimpleNamespace(
        vertices=np.zeros((4, 3), dtype=np.float32),
        tetrahedra=np.array([[0, 1, 2, 3]], dtype=np.uint32),
        labels=np.array([1], dtype=np.int32),
    )
    monkeypatch.setattr(cli.nib, "load", lambda path: object())
    monkeypatch.setattr(cli, "tetrahedralize", lambda *args, **kwargs: mesh)
    written = []
    monkeypatch.setattr(
        cli.meshio,
        "write",
        lambda path, data, file_format: written.append(path),
    )

    cli.main(["input.nii", "--output", "out/custom.vtu"])

    assert written == [Path("out/custom.vtu")]


@pytest.mark.parametrize(
    ("option", "labels", "expected"),
    [
        ("--exclude-labels", [2, 3], [0, 1, 0, 0, 4]),
        ("--include-labels", [2, 3], [0, 0, 2, 3, 0]),
    ],
)
def test_main_filters_input_labels(monkeypatch, option, labels, expected):
    image = cli.nib.Nifti1Image(
        np.array([[[0, 1, 2, 3, 4]]], dtype=np.int16), np.eye(4)
    )
    mesh = SimpleNamespace(
        vertices=np.zeros((4, 3), dtype=np.float32),
        tetrahedra=np.array([[0, 1, 2, 3]], dtype=np.uint32),
        labels=np.array([1], dtype=np.int32),
    )
    captured = []
    monkeypatch.setattr(cli.nib, "load", lambda path: image)
    monkeypatch.setattr(
        cli,
        "tetrahedralize",
        lambda filtered_image, **kwargs: (
            captured.append(np.asanyarray(filtered_image.dataobj).copy()) or mesh
        ),
    )
    monkeypatch.setattr(cli.meshio, "write", lambda *args, **kwargs: None)

    cli.main(["input.nii", option, *map(str, labels)])

    np.testing.assert_array_equal(captured[0].ravel(), expected)


@pytest.mark.parametrize(
    ("selection", "expected"),
    [
        ([], [0, 1, 1, 1, 1]),
        (["--include-labels", "2", "3"], [0, 0, 1, 1, 0]),
        (["--exclude-labels", "2", "3"], [0, 1, 0, 0, 1]),
    ],
)
def test_main_unifies_labels_after_selection(monkeypatch, selection, expected):
    image = cli.nib.Nifti1Image(
        np.array([[[0, 1, 2, 3, 4]]], dtype=np.int16), np.eye(4)
    )
    mesh = SimpleNamespace(
        vertices=np.zeros((4, 3), dtype=np.float32),
        tetrahedra=np.array([[0, 1, 2, 3]], dtype=np.uint32),
        labels=np.array([1], dtype=np.int32),
    )
    captured = []
    monkeypatch.setattr(cli.nib, "load", lambda path: image)
    monkeypatch.setattr(
        cli,
        "tetrahedralize",
        lambda filtered_image, **kwargs: (
            captured.append(np.asanyarray(filtered_image.dataobj).copy()) or mesh
        ),
    )
    monkeypatch.setattr(cli.meshio, "write", lambda *args, **kwargs: None)

    cli.main(["input.nii", *selection, "--unify-labels"])

    np.testing.assert_array_equal(captured[0].ravel(), expected)


def test_label_selection_options_are_mutually_exclusive():
    with pytest.raises(SystemExit) as error:
        cli._parse_args(
            ["input.nii", "--exclude-labels", "1", "--include-labels", "2"]
        )
    assert error.value.code == 2


def test_sizing_options_are_mutually_exclusive():
    with pytest.raises(SystemExit) as error:
        cli._parse_args(
            [
                "input.nii",
                "--tetrahedra-size",
                "1.0",
                "--refine-near-boundary",
                "0.2",
                "1.0",
                "3.0",
            ]
        )
    assert error.value.code == 2


@pytest.mark.parametrize(
    "values",
    [
        ["0", "1", "3"],
        ["1", "0.5", "3"],
        ["0.2", "1", "-3"],
        ["0.2", "1", "nan"],
    ],
)
def test_refine_near_boundary_rejects_invalid_values(values):
    with pytest.raises(SystemExit) as error:
        cli._parse_args(["input.nii", "--refine-near-boundary", *values])
    assert error.value.code == 2


def test_boundary_sizing_image_maps_distance_to_size():
    labels = np.zeros((5, 5, 5), dtype=np.int16)
    labels[1:4, 1:4, 1:4] = 2
    affine = np.eye(4)
    image = cli.nib.Nifti1Image(labels, affine)

    sizing = cli._boundary_sizing_image(image, 0.25, 2.0, 2.0)
    values = np.asanyarray(sizing.dataobj)

    assert values.shape == labels.shape
    np.testing.assert_array_equal(sizing.affine, image.affine)
    assert values[1, 2, 2] == pytest.approx(0.25)
    assert values[2, 2, 2] == pytest.approx(1.125)
    assert values[0, 0, 0] == pytest.approx(
        0.25 + (2.0 - 0.25) * np.sqrt(3.0) / 2.0
    )


def test_main_uses_boundary_sizing_after_label_filtering(monkeypatch):
    labels = np.zeros((5, 5, 5), dtype=np.int16)
    labels[1:4, 1:4, 1:4] = 2
    labels[2, 2, 2] = 3
    image = cli.nib.Nifti1Image(labels, np.eye(4))
    mesh = SimpleNamespace(
        vertices=np.zeros((4, 3), dtype=np.float64),
        tetrahedra=np.array([[0, 1, 2, 3]], dtype=np.uint32),
        labels=np.array([2], dtype=np.int32),
    )
    captured = []
    monkeypatch.setattr(cli.nib, "load", lambda path: image)
    monkeypatch.setattr(
        cli,
        "tetrahedralize",
        lambda filtered, **kwargs: captured.append((filtered, kwargs)) or mesh,
    )
    monkeypatch.setattr(cli.meshio, "write", lambda *args, **kwargs: None)

    cli.main(
        [
            "input.nii",
            "--include-labels",
            "2",
            "--refine-near-boundary",
            "0.25",
            "1.5",
            "2.0",
        ]
    )

    filtered, kwargs = captured[0]
    sizing = kwargs["tetrahedra_size"]
    assert np.all(np.asanyarray(filtered.dataobj)[filtered.dataobj == 0] == 0)
    assert sizing.shape == filtered.shape
    np.testing.assert_array_equal(sizing.affine, filtered.affine)
    assert kwargs["distance"] == 1.0
    assert kwargs["smoothing_sigma"] == 1.0


def test_main_rejects_non_vtu_output(capsys):
    with pytest.raises(SystemExit) as error:
        cli._parse_args(["input.nii.gz", "--output", "mesh.mesh"])
    assert error.value.code == 2
    assert "output path must have a .vtu suffix" in capsys.readouterr().err
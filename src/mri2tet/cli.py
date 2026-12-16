"""Command-line interface for generating VTU meshes from nibabel images.

The ``mri2tet`` command loads a labelled image, tetrahedralizes it, and writes
the resulting mesh and cell labels to a VTU file.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Sequence, cast

import meshio
import nibabel as nib
import numpy as np
from scipy import ndimage
from nibabel.spatialimages import SpatialImage

from .mesh import tetrahedralize


def _default_output_path(input_path: Path) -> Path:
    """Return a sibling VTU path, removing the complete image suffix.

    Recognized compound and single-file image suffixes are removed so that,
    for example, ``scan.nii.gz`` produces ``scan.vtu`` rather than
    ``scan.nii.vtu``. Other paths use :attr:`Path.stem`.

    :param input_path: Input image path.
    :returns: Output path in the same directory with a ``.vtu`` suffix.
    """
    name = input_path.name
    lower_name = name.lower()
    # Match the compound suffix before checking the single-file formats.
    if lower_name.endswith(".nii.gz"):
        stem = name[:-7]
    elif lower_name.endswith((".nii", ".mgz", ".mgh")):
        stem = name[:-4]
    else:
        stem = input_path.stem
    return input_path.with_name(f"{stem}.vtu")


def _filter_labels(
    image: SpatialImage,
    include_labels: Sequence[int] | None,
    exclude_labels: Sequence[int] | None,
    unify_labels: bool = False,
) -> SpatialImage:
    """Apply label selection and optionally collapse retained labels to one."""
    if (
        include_labels is None
        and exclude_labels is None
        and not unify_labels
    ):
        return image

    data = np.asanyarray(image.dataobj).copy()
    if include_labels is not None:
        data[~np.isin(data, include_labels)] = 0
    elif exclude_labels is not None:
        data[np.isin(data, exclude_labels)] = 0
    if unify_labels:
        data[data != 0] = 1
    return cast(
        SpatialImage,
        image.__class__(data, image.affine, image.header.copy()),
    )


def _positive_float(value: str) -> float:
    """Parse a positive finite CLI value."""
    try:
        converted = float(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError("value must be a positive finite number") from error
    if not np.isfinite(converted) or converted <= 0.0:
        raise argparse.ArgumentTypeError("value must be a positive finite number")
    return converted


def _boundary_sizing_image(
    image: SpatialImage,
    min_size: float,
    max_size: float,
    ramp_distance: float,
) -> SpatialImage:
    """Build a size image that coarsens with distance inside nonzero labels."""
    mask = np.asanyarray(image.dataobj) != 0
    affine = np.asarray(image.affine, dtype=np.float64)
    spacing = np.linalg.norm(affine[:3, :3], axis=0)
    padded = np.pad(mask, 1, mode="constant", constant_values=False)
    boundary = padded & ~ndimage.binary_erosion(
        padded, structure=ndimage.generate_binary_structure(3, 1), border_value=0
    )
    distance_to_boundary = ndimage.distance_transform_edt(
        ~boundary, sampling=spacing
    )[1:-1, 1:-1, 1:-1]
    fraction = np.minimum(distance_to_boundary / ramp_distance, 1.0)
    size_data = min_size + (max_size - min_size) * fraction
    return cast(
        SpatialImage,
        image.__class__(
            np.ascontiguousarray(size_data, dtype=np.float64),
            image.affine,
            image.header.copy(),
        ),
    )


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments and resolve the output path.

    :param argv: Argument strings to parse, or ``None`` to use
        the process command line.
    :returns: Parsed options, including a resolved ``output`` path.
    :raises SystemExit: If the arguments are invalid or help is requested.
    """
    parser = argparse.ArgumentParser(
        prog="mri2tet",
        description="Create a labelled tetrahedral VTU mesh from an image.",
    )
    parser.add_argument("image", type=Path, help="input labelled image")
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        help="output VTU path (default: input name with a .vtu suffix)",
    )
    sizing_group = parser.add_mutually_exclusive_group()
    sizing_group.add_argument(
        "--tetrahedra-size",
        type=float,
        default=None,
        help="maximum tetrahedron circumradius in world units (default: 1.0)",
    )
    sizing_group.add_argument(
        "--refine-near-boundary",
        type=_positive_float,
        nargs=3,
        metavar=("MIN_SIZE", "MAX_SIZE", "RAMP_DISTANCE"),
        help=(
            "use smaller tetrahedra near the foreground/background border; "
            "values are positive world-unit minimum size, maximum size, and "
            "distance over which size grows"
        ),
    )
    parser.add_argument(
        "--distance",
        type=float,
        default=1.0,
        help="maximum facet approximation distance in world units (default: 1.0)",
    )
    parser.add_argument(
        "--smoothing-sigma",
        type=float,
        default=1.0,
        help="Gaussian label-smoothing sigma in world units (default: 1.0)",
    )
    label_group = parser.add_mutually_exclusive_group()
    label_group.add_argument(
        "--exclude-labels",
        type=int,
        nargs="+",
        metavar="LABEL",
        help="set these input labels to zero before meshing",
    )
    label_group.add_argument(
        "--include-labels",
        type=int,
        nargs="+",
        metavar="LABEL",
        help="keep only these input labels and set all others to zero",
    )
    parser.add_argument(
        "--unify-labels",
        action="store_true",
        help="map all retained nonzero labels to 1 after label selection",
    )
    args = parser.parse_args(argv)
    args.output = args.output or _default_output_path(args.image)
    if args.refine_near_boundary is not None:
        min_size, max_size, _ = args.refine_near_boundary
        if max_size < min_size:
            parser.error("MAX_SIZE must be greater than or equal to MIN_SIZE")
    if args.output.suffix.lower() != ".vtu":
        parser.error("output path must have a .vtu suffix")
    return args


def main(argv: Sequence[str] | None = None) -> int:
    """Generate a VTU mesh from a labelled image.

    The input is loaded with nibabel and passed to :func:`tetrahedralize`.
    The resulting vertices, tetrahedron connectivity, and cell labels are
    written as a VTU file.

    :param argv: Argument strings to parse, or ``None`` to use the process
        command line.
    :returns: Zero after the mesh has been written successfully.
    :raises SystemExit: If image loading, tetrahedralization, or file writing
        fails. Argument parsing may also raise this exception for invalid input.
    """
    args = _parse_args(argv)
    try:
        image = cast(SpatialImage, nib.load(str(args.image)))
        image = _filter_labels(
            image,
            args.include_labels,
            args.exclude_labels,
            unify_labels=args.unify_labels,
        )
        if args.refine_near_boundary is not None:
            min_size, max_size, ramp_distance = args.refine_near_boundary
            tetrahedra_size: float | SpatialImage = _boundary_sizing_image(
                image, min_size, max_size, ramp_distance
            )
        else:
            tetrahedra_size = (
                1.0 if args.tetrahedra_size is None else args.tetrahedra_size
            )
        result = tetrahedralize(
            image,
            tetrahedra_size=tetrahedra_size,
            distance=args.distance,
            smoothing_sigma=args.smoothing_sigma,
        )
        output = meshio.Mesh(
            points=result.vertices,
            cells=[("tetra", result.tetrahedra)],
            cell_data={"label": [result.labels]},
        )
        meshio.write(args.output, output, file_format="vtu")
    except Exception as error:
        # Present library failures in the same concise format as CLI errors.
        raise SystemExit(f"mri2tet: error: {error}") from error
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

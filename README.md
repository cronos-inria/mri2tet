# mri2tet

`mri2tet` generates tetrahedral meshes from labelled 3D nibabel images using CGAL Mesh_3 and exposes results as NumPy arrays.

## Development

The reproducible development build is currently supported on 64-bit Linux via
Pixi. Install Pixi, then run `pixi install` to create the environment. The
environment includes the C++ compiler, CGAL's native dependencies, CMake,
Ninja, and Python build dependencies. CGAL is checked out from its source
repository at the ref set by `CGAL_REF` in `pixi.toml`. Set
that value to a full commit SHA to pin an exact revision. The `build` task
fetches that source and compiles `mri2tet` against it. CGAL is header-only, so
there is no separate CGAL library compilation step. Run `pixi run build` to
compile and install the package, or `pixi run test` to rebuild it and run the
test suite.

To build a source archive, run `pixi run --locked sdist`. To verify that archive
can build a wheel in the same locked environment, run:

```sh
pixi run --locked python -m build --no-isolation --wheel dist/mri2tet-0.1.0.tar.gz
```

Building from source with pip (`pip install mri2tet`) needs a C++17 compiler,
CMake, Boost, GMP, MPFR and TBB installed on the system, plus network access.
Unless `CGAL_DIR` is set (as CMake variable or environment variable), the CMake
build downloads CGAL from
`https://github.com/CGAL/cgal/archive/<ref>.tar.gz`, where `<ref>` is
`MRI2TET_CGAL_REF`. It defaults to commit `e168dd60`, a 6.1.4-dev snapshot that
contains a fix needed by `mri2tet`. This pin should become a release tag once
CGAL ships that fix. The archive is large, and offline builds fail unless
`CGAL_DIR` points to a suitable CGAL source tree or installation.

To use an installed CGAL instead, pass `-DMRI2TET_FETCH_CGAL=OFF`, for example:

```sh
pip install . -C cmake.define.MRI2TET_FETCH_CGAL=OFF
```

The Pixi workflow sets `CGAL_DIR` itself, so it never triggers the download. The
committed Pixi lockfile covers `linux-64`; other platforms and Python versions
require their own validated environment and lockfile.

## Quick start

```python
import nibabel as nib
import mri2tet

mesh = mri2tet.tetrahedralize(nib.load("labels.nii.gz"), tetrahedra_size=2.0)
vertices = mesh.vertices
cells = mesh.tetrahedra
labels = mesh.labels
```

The `mri2tet` command creates a labelled VTU mesh directly from a NIfTI or
FreeSurfer MGH/MGZ image:

```sh
mri2tet segmentation.nii.gz --tetrahedra-size 0.5 --distance 1.0 --smoothing-sigma 0.8
```

To refine the mesh near the outer border of the retained labels, use
`--refine-near-boundary MIN_SIZE MAX_SIZE RAMP_DISTANCE` instead of
`--tetrahedra-size`. For example:

```sh
mri2tet segmentation.nii.gz --refine-near-boundary 0.3 2.0 5.0
```

The three positive values are in world units. The requested circumradius bound
starts at `MIN_SIZE` near the border and increases linearly with distance until
it reaches `MAX_SIZE` at `RAMP_DISTANCE`. The distance transform treats all
nonzero labels as one foreground region and pads the volume so its exterior is
also background. The distance is measured from boundary voxel centers, so the
discrete map approximates distance from the continuous segmentation surface.
The transform uses affine voxel-axis lengths as per-axis
sampling, which is exact for orthogonal voxel axes but only approximate for a
sheared affine. `--tetrahedra-size` and `--refine-near-boundary` are mutually
exclusive.

By default, this writes `segmentation.vtu` beside the input image. Use `-o` to
choose another `.vtu` output path. Cell labels are stored as `label` data.
Use `--exclude-labels LABEL [LABEL ...]` to set selected input labels to zero,
or `--include-labels LABEL [LABEL ...]` to set every label not selected to
zero. These options are mutually exclusive. For example, to mesh only labels
1 and 3, pass `--include-labels 1 3`.
Pass `--unify-labels` to map every retained nonzero label to 1 after selection.
This makes the retained regions a single label for meshing and therefore
changes how label smoothing affects their boundaries.
The equivalent Pixi task forwards arguments to the CLI:

```sh
pixi run --locked mri2tet segmentation.nii.gz --tetrahedra-size 0.5 --distance 1.0 --smoothing-sigma 0.8
```

## Python API

`mri2tet.tetrahedralize(image, tetrahedra_size=1.0, distance=1.0, smoothing_sigma=1.0)` accepts a
three-dimensional nibabel spatial image, including NIfTI and FreeSurfer
MGH/MGZ images. Its data must be finite, integer-valued labels representable
as `int32`, with at least one nonzero voxel. Zero denotes background. Each
distinct nonzero integer label defines a subdomain and is retained as the label
for output tetrahedra.

Voxel indices identify voxel centers. Every voxel is treated as a box extending
half a voxel in each direction from its center. The image affine must be finite,
invertible, and have homogeneous bottom row `[0, 0, 0, 1]`. Translation,
rotation, reflection, anisotropic scaling, and shear are supported. Vertex
coordinates and both meshing criteria use the image's world-coordinate units.
`tetrahedra_size` is a positive finite upper bound on tetrahedron circumradius,
`distance` is a positive finite maximum facet approximation distance, and
`smoothing_sigma` is a positive finite Gaussian standard deviation used by
the label-weight mechanism, in world-coordinate units. Increasing it smooths
the represented label boundaries more strongly, but can erase thin structures.
The smoother computes weights for all labels, including background, as CGAL's
weight generator does. It uses the lengths of the voxel-axis vectors as image
spacing. For sheared affines this is an approximation to isotropic smoothing
in world space.

`tetrahedra_size` may also be a 3-D nibabel spatial image with the same shape
and affine as the label image. Its data must be finite and strictly positive,
and each value is interpreted as a local circumradius bound in world units.
CGAL samples the field by trilinear interpolation in voxel coordinates, using
the nearest edge values outside the voxel-center range. The image values are
size bounds, not distances to a border.

The result is a `TetrahedralMesh` with `vertices` shaped `(n_vertices, 3)` and
dtype `float64`, `tetrahedra` shaped `(n_tetrahedra, 4)` and dtype `uint32`, and
`labels` shaped `(n_tetrahedra,)` and dtype `int32`. Vertex coordinates are in
world space. Tetrahedron entries index rows of `vertices`, and each entry in
`labels` corresponds to the tetrahedron on the same row. The dataclass is
frozen, but its NumPy arrays are mutable.

## Licensing

This project is licensed under the GNU General Public License, version 3 or any
later version. It uses CGAL's Mesh_3 and 3D Triangulations packages, which are
licensed under the GPL. See [LICENSE](LICENSE) for the license identifier and
links to the full terms, and review the CGAL [license information](https://www.cgal.org/license.html)
before redistribution.

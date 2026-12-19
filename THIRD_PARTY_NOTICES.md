# Third-Party Notices

What a default install (`pip install image-evidence`, no extras) brings in, and under which
licences. This repo ships only its own Python code; the packages below are installed from their
own wheels. Rerun `scripts/license_check.py` in a default install before each release; it fails on
GPL or AGPL packages.

## Runtime packages

| Package | Licence |
|---|---|
| opencv-python-headless | Apache-2.0 (OpenCV), with bundled libraries below |
| numpy | BSD-3-Clause, with bundled OpenBLAS (BSD-3-Clause) and others under 0BSD, MIT, Zlib, CC0-1.0 |
| pillow | MIT-CMU |
| shapely | BSD-3-Clause, with bundled GEOS (LGPL-2.1) |

## LGPL libraries inside those wheels

Two wheels bundle libraries under the GNU Lesser General Public License as separate shared
libraries that the package loads at run time. The LGPL allows that; it asks that whoever
distributes them keeps their licence texts, lets the user replace the library, and offers its
source. An installer that copies the Python environment must keep these licence files:

- **shapely: GEOS** (LGPL-2.1), in `shapely.libs/` (Windows) or beside the module; licence text in
  `shapely-<version>.dist-info/licenses/LICENSE_GEOS`. This library uses GEOS through shapely for
  outlines, unions and clipping.
- **opencv-python-headless: FFmpeg** (LGPL-2.1, `opencv_videoio_ffmpeg*` on Windows) and, in the
  macOS wheels, further LGPL libraries (libgmp, libidn2, libunistring under LGPL-3.0; libbluray,
  libgnutls, libnettle and others under LGPL-2.1). Licence texts in
  `cv2/LICENSE-3RD-PARTY.txt`. They serve OpenCV's video and network input, which this library
  does not use.

The headless wheel has no Qt. The other libraries OpenCV bundles (libjpeg-turbo, libpng, libtiff,
OpenJPEG, libwebp, protobuf, and more) are under permissive licences, listed in the same file.

## Development only

- **`dev` extra**: pytest (MIT).

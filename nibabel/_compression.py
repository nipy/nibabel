# emacs: -*- mode: python-mode; py-indent-offset: 4; indent-tabs-mode: nil -*-
# vi: set ft=python sts=4 ts=4 sw=4 et:
### ### ### ### ### ### ### ### ### ### ### ### ### ### ### ### ### ### ### ##
#
#   See COPYING file distributed along with the NiBabel package for the
#   copyright and license terms.
#
### ### ### ### ### ### ### ### ### ### ### ### ### ### ### ### ### ### ### ##
"""Constants and types for dealing transparently with compression"""

from __future__ import annotations

import bz2
import gzip
import io
import typing as ty

try:
    from compression import zstd  # type: ignore[import-not-found]

    HAVE_ZSTD = True
except ImportError:  # PY313
    HAVE_ZSTD = False

from .deprecated import alert_future_error
from .optpkg import optional_package

if ty.TYPE_CHECKING:
    import indexed_gzip  # type: ignore[import]

    if not HAVE_ZSTD:  # PY313
        from backports import zstd  # type: ignore[import]

        HAVE_ZSTD = True

    HAVE_INDEXED_GZIP = True
    HAVE_ZSTD = True

    ModeRT = ty.Literal['r', 'rt']
    ModeRB = ty.Literal['rb']
    ModeWT = ty.Literal['w', 'wt']
    ModeWB = ty.Literal['wb']
    ModeR = ModeRT | ModeRB
    ModeW = ModeWT | ModeWB
    Mode = ModeR | ModeW

else:
    indexed_gzip, HAVE_INDEXED_GZIP, _ = optional_package('indexed_gzip')
    if not HAVE_ZSTD:  # PY313
        zstd, HAVE_ZSTD, _ = optional_package('backports.zstd')

# Collections of types for isinstance or exception matching
COMPRESSED_FILE_LIKES: tuple[type[io.IOBase], ...] = (
    bz2.BZ2File,
    gzip.GzipFile,
)
COMPRESSION_ERRORS: tuple[type[BaseException], ...] = (
    OSError,  # BZ2File
    gzip.BadGzipFile,
)

if HAVE_INDEXED_GZIP:
    COMPRESSED_FILE_LIKES += (indexed_gzip.IndexedGzipFile,)
    COMPRESSION_ERRORS += (indexed_gzip.ZranError,)
    from indexed_gzip import IndexedGzipFile  # type: ignore[import-not-found]
else:
    IndexedGzipFile = gzip.GzipFile

if HAVE_ZSTD:
    COMPRESSED_FILE_LIKES += (zstd.ZstdFile,)
    COMPRESSION_ERRORS += (zstd.ZstdError,)


# Leading bytes that identify a compressed stream
GZIP_MAGIC = b'\x1f\x8b'
BZ2_MAGIC = b'BZh'
ZSTD_MAGIC = b'\x28\xb5\x2f\xfd'


def decompress_stream(stream: io.IOBase) -> io.IOBase:
    """Decompress a seekable stream, if its first bytes show it is compressed

    Streams have no file name to take a compression extension from, so gzip,
    bzip2 and Zstandard are recognized by their magic numbers.

    Parameters
    ----------
    stream : IOBase object
        Readable, seekable stream

    Returns
    -------
    stream : IOBase object
        The input stream, at its original position, if it is not compressed.
        Otherwise, a ``BytesIO`` with the decompressed contents.
    """
    raw = ty.cast('ty.BinaryIO', stream)
    pos = raw.tell()
    raw.seek(0)
    magic = raw.read(4)
    # Compressed streams are read from the start, others are left as they were
    raw.seek(0)
    fobj: ty.Any
    if magic.startswith(GZIP_MAGIC):
        fobj = gzip.GzipFile(fileobj=raw, mode='rb')
    elif magic.startswith(BZ2_MAGIC):
        fobj = bz2.BZ2File(raw, 'rb')
    elif magic == ZSTD_MAGIC:
        fobj = zstd.ZstdFile(raw, 'rb')
    else:
        raw.seek(pos)
        return stream
    # Closing these does not close the stream they read from
    with fobj:
        return io.BytesIO(fobj.read())


class DeterministicGzipFile(gzip.GzipFile):
    """Deterministic variant of GzipFile

    This writer does not add filename information to the header, and defaults
    to a modification time (``mtime``) of 0 seconds.
    """

    def __init__(
        self,
        filename: str | None = None,
        mode: Mode | None = None,
        compresslevel: int | None = None,
        fileobj: io.FileIO | None = None,
        mtime: int = 0,
    ):
        if mode is None:
            mode = 'rb'
        modestr: str = mode

        # These two guards are adapted from
        # https://github.com/python/cpython/blob/6ab65c6/Lib/gzip.py#L171-L174
        if 'b' not in modestr:
            modestr = f'{mode}b'
        if fileobj is None:
            if filename is None:
                raise TypeError('Must define either fileobj or filename')
            # Cast because GzipFile.myfileobj has type io.FileIO while open returns ty.IO
            fileobj = self.myfileobj = ty.cast('io.FileIO', open(filename, modestr))
        # Only forward compresslevel when explicitly set; None defers to Python's runtime default
        compress_kwargs: dict[str, int] = {}
        if compresslevel is not None:
            compress_kwargs['compresslevel'] = compresslevel
        super().__init__(
            filename='',
            mode=modestr,
            fileobj=fileobj,
            mtime=mtime,
            **compress_kwargs,
        )


def gzip_open(
    filename: str,
    mode: Mode = 'rb',
    compresslevel: int | None = None,
    mtime: int = 0,
    keep_open: bool = False,
) -> gzip.GzipFile:
    """Open a gzip file for reading or writing.

    If opening a file for reading, and ``indexed_gzip`` is available,
    an ``IndexedGzipFile`` is returned.

    Otherwise (opening for writing, or ``indexed_gzip`` not available),
    a ``DeterministicGzipFile`` is returned.

    Parameters:
    -----------

    filename : str
        Path of file to open.
    mode : str
        Opening mode - either ``rb`` or ``wb``.
    compresslevel: int | None
        Compression level when writing. If None, the running Python's default is used.
    mtime: int
        Modification time used when writing a file - passed to the
        ``DetemrinisticGzipFile``. Ignored when reading.
    keep_open: bool
        Whether to keep the file handle open between reads. Ignored when writing,
        or when ``indexed_gzip`` is not present.
    """
    if not HAVE_INDEXED_GZIP or mode != 'rb':
        gzip_file = DeterministicGzipFile(filename, mode, compresslevel, mtime=mtime)

    # use indexed_gzip if possible for faster read access.  If keep_open ==
    # True, we tell IndexedGzipFile to keep the file handle open. Otherwise
    # the IndexedGzipFile will close/open the file on each read.
    else:
        gzip_file = IndexedGzipFile(filename, drop_handles=not keep_open)

    return gzip_file


def zstd_open(
    filename: str,
    mode: Mode = 'r',
    *,
    level: int | None = None,
    options: dict | None = None,
    zstd_dict: zstd.ZstdDict | None = None,
    level_or_option: int | dict | None = None,
) -> zstd.ZstdFile:
    """Open a zstd file for reading or writing.

    The specific object returned will be a ``compression.zstd.ZstdFile`` or
    a ``backports.zstd.ZstdFile``.

    Parameters
    ----------

    filename : str
        Path of file to open.
    mode : str
        Opening mode.
    zstd_dict : ZstdDict
        Dictionary used for compression/decompression.
    level : int
        Compression level when writing.
    options : dict
        Dictionary of compression/decompression options.
    """
    if level_or_option is not None:
        alert_future_error(
            'The level_or_option parameter will be removed in a future version of nibabel',
            '7.0',
            warning_rec='This warning can be silenced by using the separate level/option parameters',
            error_rec='Future errors can be avoided by using the separate level/option parameters',
            error_class=TypeError,
        )
        if level is not None or options is not None:
            raise ValueError('Only one of level_or_option, level or options may be specified')
        if isinstance(level_or_option, int):
            level = level_or_option
        else:
            options = level_or_option
    return zstd.ZstdFile(filename, mode, level=level, options=options, zstd_dict=zstd_dict)

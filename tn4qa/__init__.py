from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("tn4qa")
except PackageNotFoundError:  # running from a source tree that is not installed
    __version__ = "unknown"

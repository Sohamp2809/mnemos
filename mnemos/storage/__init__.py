"""
Storage backends for Mnemos.

The storage layer is pluggable — swap SQLite for Postgres or Redis
without changing any application code.
"""
from mnemos.storage.base import StorageBackend
from mnemos.storage.sqlite_backend import SQLiteBackend

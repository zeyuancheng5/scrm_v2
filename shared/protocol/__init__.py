"""Shared analysis protocol used by both simulation and empirical pipelines."""
import blas_guard  # noqa: F401

from protocol.pipeline import run_protocol

__all__ = ["run_protocol"]

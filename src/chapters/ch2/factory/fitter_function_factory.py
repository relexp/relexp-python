"""Builds a FitterFunctionOutput over a bounded, bucketed range.

Java reference: chapters.ch2.factory.FitterFunctionFactory
(C:\\JavaCode\\relexp-java\\src\\main\\java\\chapters\\ch2\\factory\\FitterFunctionFactory.java)
"""
from __future__ import annotations

from src.chapters.ch2.domain.fitting.fitting_parameters import FittingParameters
from src.chapters.ch2.domain.fitting.memory_fitter import MemoryFitterOutput
from src.chapters.ch2.impl.function_fitting.fitter_function_output import FitterFunctionOutput
from src.core.gadget.math.bucket_finder import BucketFinder


def produce_output(parameters: FittingParameters) -> FitterFunctionOutput:
    fitter = MemoryFitterOutput.of(_get_finder(parameters), parameters)
    return FitterFunctionOutput.of(fitter)


def _get_finder(parameters: FittingParameters) -> BucketFinder:
    return BucketFinder.closed(-parameters.range, parameters.range, parameters.delta_x)

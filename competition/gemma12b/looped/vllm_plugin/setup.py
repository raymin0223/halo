"""Declare the local model plugin for vLLM's process-wide entry point discovery."""

from setuptools import setup

setup(
    name="halo-looped-gemma-serving",
    version="0.1.0",
    py_modules=["vllm_register", "vllm_looped_gemma", "split_reader_kernels"],
    entry_points={"vllm.general_plugins": ["halo_looped_gemma=vllm_register:register"]},
)

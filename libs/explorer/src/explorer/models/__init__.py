"""Interfaces of models and the check of their outputs, without any model library.

Adapters in other packages, such as BGE-M3 in `explorer_models_local`, load the models and
implement these interfaces, so the core runs without torch.
"""

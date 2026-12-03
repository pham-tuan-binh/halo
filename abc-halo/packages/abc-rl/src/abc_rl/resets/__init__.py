"""Diverse reset states (OmniReset-style): start an episode from a stored mid-task state.

``generate`` builds validated states per (task, seed, type, index); ``episode``
restores one at an episode's reset. This package imports nothing heavy so the
episode environment can import ``episode`` alone.
"""

"""The files that jobs on the cluster read and write, and the export of their input.

A job on the cluster has no database. It reads its texts from files and writes the vectors
into files, which the batch tools import on the computer of the maintainer or the serving
node.
"""

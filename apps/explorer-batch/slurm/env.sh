# Paths of the environment on the MFF cluster. Every job script of this folder sources it.
#
# Everything lies in /work/$USER/explorer: /home has a quota of 10 GB, and the environment
# with torch, the model and the cache of uv take about 12 GB. Without these variables, uv
# would write to /home, and its installer would change ~/.bashrc and write a receipt to
# ~/.config/uv.

root=/work/$USER/explorer

# The installer of uv puts uv here, leaves the shell profiles alone and writes no receipt.
export UV_UNMANAGED_INSTALL=$root/bin
export UV_PYTHON_INSTALL_DIR=$root/python
export UV_CACHE_DIR=$root/cache/uv
# Outside the copy of the repository, so that a new copy replaces the old one whole and
# the environment stays.
export UV_PROJECT_ENVIRONMENT=$root/venv
export HF_HOME=$root/cache/hf
# The programs of the environment come first, so that a job script starts explorer-batch
# itself and a signal reaches it without uv in between.
export PATH=$root/bin:$UV_PROJECT_ENVIRONMENT/bin:$PATH

unset root

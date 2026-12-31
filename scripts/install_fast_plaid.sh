#!/usr/bin/env bash
# FastPlaid 1.7 for the retrieval server and the index. PyLate 1.6.0 asks for an older version, whose index format differs, so pip
# has to install this one without checking PyLate's wish. The last part of the version is the version of PyTorch.
#
#   bash scripts/install_fast_plaid.sh       after: pip install -e ".[retriever]"
source "$(dirname "$0")/common.sh"
torch=$("$PYTHON" -c 'import torch; print(torch.__version__.split("+")[0].replace(".", ""))')
"$PYTHON" -m pip install --no-deps "fast-plaid==1.7.0.$torch"
"$PYTHON" -c 'from importlib.metadata import version; import fast_plaid.search; print("FastPlaid", version("fast-plaid"), "is ready")'

import os, runpy, sys
from transformers.models.mixtral import modeling_mixtral as M
M.MixtralDecoderLayer.mlp = property(lambda self: self.block_sparse_moe)
sys.argv = [os.path.join(os.path.dirname(os.path.abspath(__file__)), "stock_reference.py")] + sys.argv[1:]
runpy.run_path(sys.argv[0], run_name="__main__")

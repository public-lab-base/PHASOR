import os, runpy, sys
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
if sys.argv[sys.argv.index("--system") + 1] != "phasor":
    import baselines
    G = int(os.environ.get("GROUP", 4)); baselines.GROUP = G; _init = baselines.Reader.__init__
    baselines.Reader.__init__ = lambda self, lay, kind="A", stages=None: _init(self, lay, kind, G if stages is None else min(stages, G))
runpy.run_path(os.path.join(HERE, "serve.py"), run_name="__main__")

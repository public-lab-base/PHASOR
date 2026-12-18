import os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); p = os.path.join(HERE, "serve.py"); s = open(p).read(); a = "        import baselines\n"
assert s.count(a) == 1
sys.argv[0] = p
exec(compile(s.replace(a, "        import baselines, fast_victims; baselines.Apex, baselines.FlashMoE = fast_victims.Apex, fast_victims.FlashMoE\n"), p, "exec"), {"__name__": "__main__", "__file__": p})

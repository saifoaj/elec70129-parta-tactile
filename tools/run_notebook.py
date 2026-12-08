"""Run a notebook top to bottom in a fresh kernel and save it with its outputs, like VS Code's Restart + Run All + Save.

Usage (from the PartA folder):  .venv/bin/python tools/run_notebook.py 02_shape.ipynb
The notebook file is saved after every cell, so its outputs show the progress. Stops at the first error.
"""
import json, sys, time
from queue import Empty
from jupyter_client.manager import start_new_kernel

def lines(s):
    parts = s.split("\n")
    return [l + "\n" for l in parts[:-1]] + ([parts[-1]] if parts[-1] else [])

def save(nb, path):
    with open(path, "w") as f:
        json.dump(nb, f, indent=1, ensure_ascii=False); f.write("\n")

def main(path):
    nb = json.load(open(path))
    code_cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
    for c in code_cells:                                  # a fresh run: clear old outputs and counters
        c["outputs"], c["execution_count"] = [], None
    save(nb, path)
    km, kc = start_new_kernel(kernel_name="python3")
    t_all = time.time()
    try:
        for k, cell in enumerate(code_cells, 1):
            t0 = time.time()
            msg_id = kc.execute("".join(cell["source"]), store_history=True)
            outputs, failed = [], False
            while True:
                try:
                    msg = kc.get_iopub_msg(timeout=60)
                except Empty:
                    if not km.is_alive():
                        raise RuntimeError("the kernel died")
                    continue
                if msg["parent_header"].get("msg_id") != msg_id:
                    continue
                kind, content = msg["msg_type"], msg["content"]
                if kind == "status" and content["execution_state"] == "idle":
                    break
                if kind == "execute_input":
                    cell["execution_count"] = content["execution_count"]
                elif kind == "stream":
                    if outputs and outputs[-1]["output_type"] == "stream" and outputs[-1]["name"] == content["name"]:
                        outputs[-1]["text"] = lines("".join(outputs[-1]["text"]) + content["text"])
                    else:
                        outputs.append({"output_type": "stream", "name": content["name"], "text": lines(content["text"])})
                elif kind in ("display_data", "execute_result"):
                    data = {m: (lines(v) if isinstance(v, str) and m.startswith("text/") else v) for m, v in content["data"].items()}
                    out = {"output_type": kind, "data": data, "metadata": content.get("metadata", {})}
                    if kind == "execute_result":
                        out["execution_count"] = content["execution_count"]
                    outputs.append(out)
                elif kind == "clear_output":
                    outputs = []
                elif kind == "error":
                    outputs.append({"output_type": "error", "ename": content["ename"], "evalue": content["evalue"],
                                    "traceback": content["traceback"]})
                    failed = True
            cell["outputs"] = outputs
            save(nb, path)
            print(f"[{time.strftime('%H:%M:%S')}] cell {k}/{len(code_cells)} done in {time.time() - t0:.1f} s", flush=True)
            if failed:
                print(f"ERROR in cell {k}: {outputs[-1]['ename']}: {outputs[-1]['evalue']}", flush=True)
                return 1
        print(f"finished {path} in {(time.time() - t_all) / 60:.1f} min", flush=True)
        return 0
    finally:
        kc.stop_channels()
        km.shutdown_kernel(now=True)

if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))

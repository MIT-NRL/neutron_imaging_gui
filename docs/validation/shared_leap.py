import contextlib
import io

import numpy as np
from chunk_seams import phantom
from neutron_imaging_tools.reconstruction import reconstruct_leap_chunk
from neutron_imaging_tools.workflow_runner import _filters


def main():
    m, data = phantom(0, 32)
    for rigid in (False, True):
        if rigid:
            poses = np.zeros((len(data), 5))
            poses[:, 3] = np.linspace(-0.75, 0.75, len(data))
            m._rigid_poses = poses
        for method in ["RWLS", "SIRT", "MLTR", "ASDPOCS", "RWLS+TV", "MLTR+TV"]:
            name = method.split("+")[0]
            filters = _filters(
                {
                    "reconstruction": {
                        "method": name,
                        "regularization": {"beta": 100.0, "delta": 0.01}
                        if "+" in method or name == "ASDPOCS"
                        else {},
                    }
                }
            )

            def solve(batch, name=name, filters=filters):
                with contextlib.redirect_stdout(io.StringIO()):
                    return reconstruct_leap_chunk(
                        m,
                        data.copy(),
                        slice_start=0,
                        chunk_size=32,
                        pad_each=0,
                        iterative_method=name,
                        num_iter=5,
                        filters=filters,
                        projector_batch=batch,
                        progress=lambda *args: None,
                    ).recon_core

            ref = solve(None)
            out = solve(8)
            rms = np.sqrt(np.mean((ref - out) ** 2) / np.mean(ref**2))
            print(rigid, method, rms, flush=True)
            assert np.isfinite(rms) and rms < 0.001


if __name__ == "__main__":
    main()

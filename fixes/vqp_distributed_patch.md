# Fix 1 — vector_quantize_pytorch distributed import patch

ROCm on Windows doesn't ship `torch.distributed` with the full distributed-training
backend, and `vector_quantize_pytorch` imports it unconditionally, which crashes on load.

**File:**
`C:\Users\<USER>\AppData\Local\Programs\Python\Python312\Lib\site-packages\vector_quantize_pytorch\lookup_free_quantization.py`

**Find (lines 14–15):**

```python
import torch.distributed as dist
from torch.distributed import nn as dist_nn
```

**Replace with:**

```python
try:
    import torch.distributed as dist
    from torch.distributed import nn as dist_nn
except (ImportError, AttributeError):
    import types
    dist = types.SimpleNamespace(
        is_initialized=lambda: False,
        get_world_size=lambda: 1,
    )
    dist_nn = None
```

Use 4 spaces per indent level, not tabs. If you copy this out of GitHub's rendered
view and hit `IndentationError`, that's why — paste it into VS Code and it'll flag
any bad whitespace.

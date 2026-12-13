# Cholesky updates

```{eval-rst}
.. currentmodule:: dpgmm.cholesky_update
```

Batched rank-1 updates of Cholesky factors, used by the full-covariance sampler
(see [](../background.md#rank-1-cholesky-updates)). Most users only need the
sampler's `cholesky_backend` argument; these classes are for using the updates
on their own.

```python
import torch
from dpgmm.cholesky_update import CholeskyUpdateAdapter

updater = CholeskyUpdateAdapter.get_cholesky_updater(torch.device("cuda"))
# L' L'^T = L L^T + beta * v v^T, for a batch of B factors of size D x D
new_L = updater.cholesky_update(L, v, multiplier=beta)  # (B, D, D), (B, D), (B,)
```

```{eval-rst}
.. autoclass:: CholeskyUpdateAdapter
   :members: get_cholesky_updater

.. autoclass:: CholeskyUpdateBase
   :members: cholesky_update

.. py:data:: CholeskyBackend

   ``Literal["auto", "torch", "triton"]``: the implementation to use. See
   :doc:`../guide/gpu`.
```

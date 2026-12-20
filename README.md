<p align="center">
  <img src="docs/_static/logo-transparent.png" alt="nqxpack" width="420">
</p>

# NQXPack

A library to save and load objects coming from Scientific Machine Learning libraries, with a special attention to Neural Quantum States from NetKet.

Goals:
- Simple format, possible to hand-edit and inspect manually;
- Compatibility among Python version;
- Allows to load Neural Networks with a single ``load`` command;

## Usage

Install with 

```bash
uv add nqxpack
```
or (but seriously, stop using pip and start using uv)
```bash
pip install nqxpack
```

For NetKet support, install both `nqxpack` and `netket` — the serializers are
discovered automatically via the `nqxpack_registry` entry point:

```bash
uv add nqxpack netket
```

### With `flax.linen`

Save a dictionary containing the model and the parameters.
Note that you cannot serialise jax arrays directly — convert them to NumPy
arrays first with `jax.tree.map(np.asarray, variables)`.

```python
import nqxpack
import jax
from flax import linen as nn
import numpy as np

model = nn.Sequential((
    nn.Dense(features=2),
    nn.gelu,
    nn.Dense(features=1),
    jax.numpy.squeeze,
))

variables = model.init(jax.random.key(1), jax.numpy.ones((2, 4)))
variables_np = jax.tree.map(np.asarray, variables)

nqxpack.save({"model": model, "variables": variables_np}, "mymodel.nk")

loaded_dict = nqxpack.load("mymodel.nk")
loaded_model, loaded_variables = loaded_dict["model"], loaded_dict["variables"]
```

### With `flax.nnx`

```python
import nqxpack
import jax
from flax import nnx

rngs = nnx.Rngs(0)
model = nnx.Sequential(
    nnx.Linear(1, 4, rngs=rngs),
    nnx.Linear(4, 2, rngs=rngs),
)

graphdef, variables = nnx.split(model)

nqxpack.save({"graphdef": graphdef, "variables": variables.to_pure_dict()}, "mymodel.nk")

loaded_dict = nqxpack.load("mymodel.nk")
loaded_graphdef = loaded_dict["graphdef"]
loaded_variables = loaded_dict["variables"]

loaded_model = nnx.merge(loaded_graphdef, loaded_variables)
```

### With NetKet

NetKet types (Hilbert spaces, samplers, operators, variational states) are
serialized through serializers that live in the NetKet package itself,
discovered automatically via the `nqxpack_registry` entry point.

```python
import nqxpack
import netket as nk

hi = nk.hilbert.Spin(0.5, 10)
nqs_state = nk.vqs.MCState(
    nk.sampler.MetropolisLocal(hi),
    nk.models.RBM(alpha=4),
)
operator = nk.operator.spin.sigmax(hi, 1)

# print expectation value:
nqs_state.expect(operator)

nqxpack.save(nqs_state, "nqs_state.nk")
nqs_state_loaded = nqxpack.load("nqs_state.nk")

nqs_state_loaded.expect(operator)
```

### Per-call options

Some serializers accept per-call options that modify their behavior without
changing the saved data. Options are passed as a dictionary to `save()` or
`load()`:

```python
# Save the Monte-Carlo sample cache so it need not be regenerated on reload
nqxpack.save(state, "state.nk", options={"save_sample_cache": True})
```

Available options can be listed with:

```python
nqxpack.list_options()          # all options
nqxpack.list_options("save")    # save-time options only
nqxpack.list_options("load")    # load-time options only
```

### Extending nqxpack with custom types

Third-party packages can register serializers for their own types using the
`nqxpack_registry` entry point. Add to your `pyproject.toml`:

```toml
[project.entry-points."nqxpack_registry"]
mypackage = "mypackage._nqxpack_registry"
```

Then create `mypackage/_nqxpack_registry.py` that registers serializers when
imported:

```python
from nqxpack.registry import register_serialization

from mypackage import MyType


def serialize_mytype(obj):
    return {"value": obj.value}


def deserialize_mytype(data):
    return MyType(value=data["value"])


register_serialization(MyType, serialize_mytype, deserialize_mytype)
```

See `nqxpack.registry` for the full registration API.

## The format

The format is a single zip file. You can decompress it yourself and look into it.

## Feedback required

If you use this library, please let us know of any issue you might find.

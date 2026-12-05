"""Extract an EnergyEMLEMACE model to the JSON format of Symmetrix
(https://github.com/wcwitt/symmetrix), which must be installed."""

import copy
import json
import tempfile
from argparse import ArgumentParser
from importlib.metadata import version

import numpy as np
import torch
from e3nn import o3

from emle_mace.models import EnergyEMLEMACE
from emle_mace.tools.model_utils import extract_config_emle_mace_model


def _offsets(irreps):
    """l -> (offset, multiplicity) for irreps in which each l appears once"""
    out, offset = {}, 0
    for mul, ir in irreps:
        if ir.l in out:
            raise RuntimeError(f"Irreps {irreps} repeat l={ir.l}.")
        out[ir.l] = (offset, mul)
        offset += mul * ir.dim
    return out


def _blocks(f, irreps_in, irreps_out):
    """Matrices W[l][k_in, k_out] of the equivariant linear map f, read off its
    action on the m=0 component of each input channel, so that no assumption is
    made about e3nn's normalizations."""
    off_in, off_out = _offsets(irreps_in), _offsets(irreps_out)
    rows = [(l, k) for l, (_, mul) in off_in.items() for k in range(mul)]
    x = torch.zeros(len(rows) + 1, irreps_in.dim, dtype=torch.float64)
    for row, (l, k) in enumerate(rows):
        x[row, off_in[l][0] + k * (2 * l + 1)] = 1.0
    with torch.no_grad():
        y = f(x).numpy(force=True)
    if np.abs(y[-1]).max() > 0:
        raise RuntimeError("Linear maps with a bias are not supported.")
    blocks, row = {}, 0
    for l, (_, mul) in off_in.items():
        if l in off_out:
            o, mul_out = off_out[l]
            blocks[l] = y[row : row + mul, o : o + mul_out * (2 * l + 1) : 2 * l + 1]
        row += mul
    return blocks


def current_emle_model(model):
    """Rebuild an EnergyEMLEMACE model saved by an older emle-mace with the
    installed one, as emle-engine does, so that it has all attributes."""
    attributes = ("_col_q_core", "use_fixed_q_core", "use_s_cap", "k_alpha_cap_hi")
    if all(hasattr(model, a) for a in attributes):
        return model
    config = extract_config_emle_mace_model(model)
    if "error" in config:
        raise RuntimeError(f"Failed to extract model config: {config['error']}")
    current = EnergyEMLEMACE(**config).double()
    current.load_state_dict(model.state_dict(), strict=False)
    return current.eval()


def extract_emle_readouts(model, elements):
    """The part of an EnergyEMLEMACE model after the second-layer product M1:

        H2[l]  = M1[l] @ H2_weights_for_M1[l] + M0[l] @ H2_weights_for_M0[a][l]
        out    = M0[l] @ readout_1_weights[l]  +  gated readout of H2,

    where a is the element, each product acts on the channel index for every m,
    and the gated readout is, with s = H2[0] @ readout_2_weights_1[0] holding
    the hidden scalars followed by the gates of l = 1, 2, ...,

        out[0] += c_s silu(s_scalars) @ readout_2_weights_2[0]
        out[l] += (H2[l] @ readout_2_weights_1[l] * c_g silu(s_gates_l)) @ readout_2_weights_2[l].

    out is the sum of the readouts for each atom, [scalars, 1o, 2e] in e3nn's
    component order; out[0] has the columns listed in "columns", the first
    being the energy without the atomic energies (the model's "interaction_energy").
    The per-element caps, the total-charge correction and the k_alpha mapping
    that turn these columns into the model's outputs are not applied; their
    parameters are stored alongside.
    """
    inter_1 = model.interactions[1]
    prod_0, prod_1 = model.products
    readout_2 = model.readouts[-1]
    gate = readout_2.equivariant_nonlin
    irreps_hidden = prod_0.linear.irreps_out
    irreps_last = prod_1.linear.irreps_out
    L_out = irreps_last.lmax
    num_types = len(model.atomic_numbers)
    eye = torch.eye(num_types, dtype=torch.float64)

    def matrices(blocks):
        return [blocks[l].tolist() for l in range(L_out + 1)]

    w0 = _blocks(prod_0.linear, prod_0.linear.irreps_in, irreps_hidden)
    H2_for_M1 = _blocks(prod_1.linear, prod_1.linear.irreps_in, irreps_last)
    H2_for_M0 = []
    for i in elements:
        skip = _blocks(
            lambda x, i=i: inter_1.skip_tp(x, eye[i].expand(len(x), -1)),
            irreps_hidden,
            irreps_last,
        )
        H2_for_M0.append(matrices({l: w0[l] @ skip[l] for l in skip}))

    num_out = {l: mul for l, (_, mul) in _offsets(readout_2.irreps_out).items()}
    if len(model.readouts) == 2:
        linear = model.readouts[0].linear
        r1 = _blocks(linear, linear.irreps_in, linear.irreps_out)
        readout_1 = matrices({l: w0[l] @ r1[l] for l in r1})
    else:  # use_last_readout_only
        readout_1 = [
            np.zeros((irreps_hidden[0].mul, num_out[l])).tolist()
            for l in range(L_out + 1)
        ]

    for acts in (gate.act_scalars, gate.act_gates):
        if any(act.f is not torch.nn.functional.silu for act in acts.acts if act):
            raise RuntimeError("Only SiLU readout activations are supported.")
    lin_1, lin_2 = readout_2.linear_1, readout_2.linear_2
    weights_1 = _blocks(lin_1, lin_1.irreps_in, lin_1.irreps_out)
    weights_2 = _blocks(lin_2, lin_2.irreps_in, lin_2.irreps_out)
    num_hidden = [gate.irreps_scalars.dim] + [mul for mul, _ in gate.irreps_gated]
    if [ir.l for _, ir in gate.irreps_gated] != list(range(1, L_out + 1)):
        raise RuntimeError(f"Unsupported gated irreps {gate.irreps_gated}.")

    def per_element(name):
        return getattr(model, name).double()[elements].tolist()

    def cap(name):
        if not getattr(model, f"use_{name}"):
            return None
        return [per_element(f"{name}_lo"), per_element(f"{name}_hi")]

    columns = {
        "energy": 0,
        "valence_widths": 1,
        "core_charges": model._col_q_core,
        "charges": model._col_charges,
        "k_alpha": model._col_k_alpha,
    }
    return {
        "version": 1,
        "L_out": L_out,
        "num_out": [num_out[l] for l in range(L_out + 1)],
        "columns": columns,
        "H2_weights_for_M0": H2_for_M0,
        "H2_weights_for_M1": matrices(H2_for_M1),
        "readout_1_weights": readout_1,
        "readout_2_num_hidden": num_hidden,
        "readout_2_weights_1": matrices(weights_1),
        "readout_2_weights_2": matrices(weights_2),
        "readout_2_scale_factor": gate.act_scalars.acts[0].cst,
        "readout_2_gate_scale_factor": (
            gate.act_gates.acts[0].cst if L_out > 0 else 1.0
        ),
        "core_charges_fixed": (
            per_element("q_core_fixed") if model.use_fixed_q_core else None
        ),
        "valence_widths_cap": cap("s_cap"),
        "core_charges_cap": None if model.use_fixed_q_core else cap("q_core_cap"),
        "charges_cap": cap("q_cap"),
        "k_alpha_cap": (
            [
                model.k_alpha_cap_lo,
                model.k_alpha_cap_hi,
                model.k_alpha_cap_a,
                model.k_alpha_cap_z0,
            ]
            if model.use_flexible_alpha and model.k_alpha_cap_hi > 0
            else None
        ),
        "a_Thole": model.a_Thole.item(),
        "alpha_v_ratios": per_element("elements_alpha_v_ratios"),
        "quadrupole_to_cartesian": model.quad_to_cartesian.double().tolist(),
    }


def extract_symmetrix(model_file, species=None, **kwargs):
    """Symmetrix model data of the EnergyEMLEMACE model in model_file: the keys
    of a standard MACE, whose readouts give the energy, and all the readouts
    under "emle" (see extract_emle_readouts). species and kwargs are passed to
    symmetrix.extract_mace_data.extract_mace_data."""
    from mace.modules.blocks import (
        LinearReadoutBlock,
        NonLinearReadoutBlock,
        RealAgnosticResidualInteractionBlock,
        ScaleShiftBlock,
    )
    from symmetrix.extract_mace_data import extract_mace_data

    model = torch.load(model_file, map_location="cpu", weights_only=False).double()
    model = current_emle_model(model)
    if isinstance(model.interactions[0], RealAgnosticResidualInteractionBlock):
        raise RuntimeError("A residual first interaction is not supported.")

    # Symmetrix expects scale_shift and the scalar readouts of a standard MACE:
    # give it a copy that has them, holding the scalar part of the model's
    # readouts that gives the energy (the first output).
    readout = model.readouts[-1]
    if readout.equivariant_nonlin.irreps_scalars.dim != 16:
        raise RuntimeError("Symmetrix supports readouts with 16 hidden scalars only.")
    scalars = o3.Irreps([(model.products[0].linear.irreps_out[0].mul, (0, 1))])

    def scalar_weights(linear, columns):
        return linear.weight_view_for_instruction(0)[:, columns].flatten()

    standard = copy.copy(model)
    standard._modules = dict(model._modules)
    standard.scale_shift = ScaleShiftBlock(scale=1.0, shift=0.0)
    product = copy.copy(model.products[1])
    product._modules = dict(product._modules)
    product.linear = o3.Linear(scalars, scalars)
    readout_1 = LinearReadoutBlock(scalars)
    readout_2 = NonLinearReadoutBlock(
        scalars, o3.Irreps("16x0e"), torch.nn.functional.silu
    )
    with torch.no_grad():
        product.linear.weight.copy_(
            scalar_weights(model.products[1].linear, slice(None))
        )
        readout_1.linear.weight.zero_()  # use_last_readout_only
        if len(model.readouts) == 2:
            readout_1.linear.weight.copy_(
                scalar_weights(model.readouts[0].linear, 0)
            )
        readout_2.linear_1.weight.copy_(scalar_weights(readout.linear_1, slice(16)))
        readout_2.linear_2.weight.copy_(scalar_weights(readout.linear_2, 0))
    standard.products = torch.nn.ModuleList([model.products[0], product])
    standard.readouts = torch.nn.ModuleList([readout_1, readout_2])
    with tempfile.TemporaryDirectory() as tmp:
        torch.save(standard, f"{tmp}/model")
        output = extract_mace_data(f"{tmp}/model", species, **kwargs)
    zs = model.atomic_numbers.tolist()
    output["emle"] = extract_emle_readouts(
        model, [zs.index(a) for a in output["atomic_numbers"]]
    )
    return output


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--model", "-m", required=True, help="Torch model file.")
    parser.add_argument(
        "--atomic-numbers",
        "-Z",
        type=int,
        nargs="+",
        help="Atomic numbers to keep (default: all).",
    )
    parser.add_argument("--num-spline-points", type=int, default=1024)
    parser.add_argument("--output", "-o", required=True, help="Output JSON file.")
    args = parser.parse_args()
    output = extract_symmetrix(
        args.model, args.atomic_numbers, num_spline_points=args.num_spline_points
    )
    output["extracted_with"] = {
        p: version(p) for p in ("emle-mace", "symmetrix", "mace-torch", "torch")
    }
    with open(args.output, "w") as f:
        json.dump(output, f)

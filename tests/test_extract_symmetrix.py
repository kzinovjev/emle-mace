"""Extraction of EnergyEMLEMACE models for Symmetrix, checked against PyTorch
with a NumPy evaluation of the extracted data."""

import numpy as np
import pytest
import torch
from e3nn import o3
from mace import modules
from scipy.interpolate import CubicHermiteSpline

from emle_mace.models import EnergyEMLEMACE
from emle_mace.tools.extract_symmetrix import extract_symmetrix

pytest.importorskip("symmetrix")


def evaluate(js, types, positions):
    """Summed readouts [num_atoms, num_out] from the extracted data, and the
    energies of the atoms from the readouts of a standard MACE"""
    C, l_max, L_max, T = (
        js[k] for k in ("num_channels", "l_max", "L_max", "num_elements")
    )
    emle = js["emle"]
    num_lm, num_LM, N = (l_max + 1) ** 2, (L_max + 1) ** 2, len(types)
    types = np.asarray(types)

    # edges: centre i, neighbour j
    d = positions[:, None] - positions[None]
    r = np.linalg.norm(d, axis=-1)
    i, j = np.nonzero((r < js["r_cut"]) & ~np.eye(N, dtype=bool))
    r = r[i, j]
    Y = o3.spherical_harmonics(
        list(range(l_max + 1)),
        torch.tensor(d[i, j]),
        normalize=True,
        normalization="component",
    ).numpy() / (2 * np.sqrt(np.pi))
    pair = np.where(
        types[i] <= types[j],
        types[i] * (2 * T - types[i] - 1) // 2 + types[j],
        types[j] * (2 * T - types[j] - 1) // 2 + types[i],
    )

    def radial(layer):
        values = np.array(js[f"radial_spline_values_{layer}"])
        derivs = np.array(js[f"radial_spline_derivs_{layer}"])
        grid = np.linspace(js["radial_spline_r_min"], js["r_cut"], values.shape[-1])
        R = np.empty((len(r), values.shape[1]))
        for p in range(len(values)):
            R[pair == p] = CubicHermiteSpline(grid, values[p], derivs[p], axis=1)(
                r[pair == p]
            ).T
        return R

    def product(layer, A, num_out):
        spec = np.array(js[f"B{layer}_spec"])
        B = np.zeros((N, max(num_lm, spec[:, 0].max() + 1), C))
        B[:, :num_lm] = A
        for (q, a, b), c in zip(spec, js[f"B{layer}_coefficients"]):
            B[:, q] += c * B[:, a] * B[:, b]
        M = np.zeros((N, num_out, C))
        weights = np.array(js[f"M{layer}_weights"])[types]
        for e, (o, q, n) in enumerate(js[f"M{layer}_spec"]):
            M[:, o : o + n] += weights[:, e, None, :] * B[:, q : q + n]
        return M

    def per_l(M, weights, L):
        """M[:, lm, k] @ weights[l][k, k'] for each l, with weights [l] or [atom][l]"""
        out = []
        for l in range(L + 1):
            W = (
                np.array(weights[l])
                if np.ndim(weights[0]) == 2
                else np.array([w[l] for w in weights])
            )
            out.append(
                np.einsum(
                    "nmk,nkc->nmc" if W.ndim == 3 else "nmk,kc->nmc",
                    M[:, l * l : (l + 1) ** 2],
                    W,
                )
            )
        return out

    # first layer
    assert not js["A0_scaled"] and not js["A1_scaled"] and not js["has_zbl"]
    R0 = radial(0).reshape(len(r), l_max + 1, C)
    H0 = np.reshape(js["H0_weights"], (T, C))
    Phi0 = np.zeros((N, num_lm, C))
    l_of_lm = np.repeat(np.arange(l_max + 1), 2 * np.arange(l_max + 1) + 1)
    np.add.at(Phi0, i, R0[:, l_of_lm] * Y[:, :, None] * H0[types[j]][:, None])
    A0 = np.concatenate(
        per_l(
            Phi0,
            [[np.reshape(w, (C, C)) for w in js["A0_weights"][t]] for t in types],
            l_max,
        ),
        1,
    )
    M0 = product(0, A0, num_LM)
    H1 = np.concatenate(
        per_l(M0, np.reshape(js["H1_weights"], (L_max + 1, C, C)), L_max), 1
    )

    # second layer
    R1 = radial(1).reshape(len(r), -1, C)
    spec = np.array(js["Phi1_spec"])
    CG_Y = np.zeros((len(r), len(spec)))
    for (q, lm1), c in zip(js["Phi1_cg_spec"], js["Phi1_clebsch_gordan"]):
        CG_Y[:, q] += c * Y[:, lm1]
    Phi1 = np.zeros((N, spec[:, 0].max() + 1, C))
    for q, (lme, le, lm2) in enumerate(spec):
        np.add.at(Phi1[:, lme], i, CG_Y[:, q, None] * R1[:, le] * H1[j, lm2])
    A1, lme = np.zeros((N, num_lm, C)), 0
    for l in range(l_max + 1):
        W = np.reshape(js["A1_weights"][l], (-1, C, C))
        for m in range(2 * l + 1):
            A1[:, l * l + m] = np.einsum(
                "nek,ekc->nc", Phi1[:, lme + m * len(W) : lme + (m + 1) * len(W)], W
            )
        lme += (2 * l + 1) * len(W)
    L_out = emle["L_out"]
    M1 = product(1, A1, (L_out + 1) ** 2)
    H2 = [
        a + b
        for a, b in zip(
            per_l(M1, emle["H2_weights_for_M1"], L_out),
            per_l(M0, [emle["H2_weights_for_M0"][t] for t in types], L_out),
        )
    ]

    # readouts
    def silu(x):
        return x / (1 + np.exp(-x))

    out = per_l(M0, emle["readout_1_weights"], L_out)
    hidden = [h @ np.array(w) for h, w in zip(H2, emle["readout_2_weights_1"])]
    sizes = np.cumsum(emle["readout_2_num_hidden"])
    out[0] += (
        emle["readout_2_scale_factor"]
        * silu(hidden[0][:, :, : sizes[0]])
        @ np.array(emle["readout_2_weights_2"][0])
    )
    for l in range(1, L_out + 1):
        gates = emle["readout_2_gate_scale_factor"] * silu(
            hidden[0][:, :, sizes[l - 1] : sizes[l]]
        )
        out[l] += (hidden[l] * gates) @ np.array(emle["readout_2_weights_2"][l])
    H2 = M1[:, 0] @ np.reshape(js["H2_weights_for_M1"], (C, C)) + np.einsum(
        "nk,nkc->nc", M0[:, 0], np.reshape(js["H2_weights_for_M0"], (T, C, C))[types]
    )
    energies = M0[:, 0] @ np.array(js["readout_1_weights_for_M0"]) + js[
        "readout_2_scale_factor"
    ] * silu(H2 @ np.reshape(js["readout_2_weights_1"], (16, C)).T) @ np.array(
        js["readout_2_weights_2"]
    )
    # [n, 2l+1, num_out_l] -> e3nn layout
    out = np.concatenate([o.transpose(0, 2, 1).reshape(N, -1) for o in out], axis=1)
    return out, energies


def outputs(emle, out, types, total_charge):
    """The model's outputs from the summed readouts"""
    types = np.asarray(types)

    def capped(x, cap):
        if cap is None:
            return x
        lo, hi = np.array(cap)[:, types]
        return lo + (hi - lo) / (1 + np.exp(-4 * x / (hi - lo)))

    col = emle["columns"]
    num_scalars = emle["num_out"][0]
    res = {"interaction_energy": out[:, 0].sum()}
    res["valence_widths"] = capped(
        out[:, col["valence_widths"]], emle["valence_widths_cap"]
    )
    if emle["core_charges_fixed"] is not None:
        res["core_charges"] = np.array(emle["core_charges_fixed"])[types]
    else:
        res["core_charges"] = capped(
            out[:, col["core_charges"]], emle["core_charges_cap"]
        )
    q = capped(out[:, col["charges"]], emle["charges_cap"])
    res["charges"] = q - (q.sum() - total_charge) / len(q)
    if col["k_alpha"] >= 0:
        z = out[:, col["k_alpha"]]
        if emle["k_alpha_cap"] is None:
            res["k_alpha"] = (1 + z) ** 2
        else:
            lo, hi, a, z0 = emle["k_alpha_cap"]
            res["k_alpha"] = lo + (hi - lo) / (1 + np.exp(-(a * z + z0)))
    if emle["L_out"] >= 1:
        res["atomic_dipoles"] = out[:, num_scalars : num_scalars + 3]
    if emle["L_out"] >= 2:
        res["atomic_quadrupoles"] = np.einsum(
            "kij,nk->nij",
            emle["quadrupole_to_cartesian"],
            out[:, num_scalars + 3 : num_scalars + 8],
        )
    return res


@pytest.mark.parametrize(
    "hidden_irreps, options",
    [
        ("8x0e + 8x1o", {"max_static_L": 1}),
        ("8x0e + 8x1o + 8x2e", {"max_static_L": 2, "use_flexible_alpha": True}),
        (
            "8x0e + 8x1o + 8x2e",
            {
                "max_static_L": 2,
                "use_flexible_alpha": True,
                "k_alpha_cap_lo": 0.5,
                "k_alpha_cap_hi": 2.0,
                "q_core_fixed": [1.0, 4.0, 6.0],
                "s_cap_lo": [0.2, 0.3, 0.3],
                "s_cap_hi": [0.5, 0.7, 0.6],
            },
        ),
    ],
)
def test_extract_symmetrix(tmp_path, hidden_irreps, options):
    torch.set_default_dtype(torch.float64)
    torch.manual_seed(0)
    zs = [1, 6, 8]
    model = EnergyEMLEMACE(
        r_max=5.0,
        num_bessel=8,
        num_polynomial_cutoff=6,
        max_ell=3,
        interaction_cls=modules.interaction_classes[
            "RealAgnosticResidualInteractionBlock"
        ],
        interaction_cls_first=modules.interaction_classes[
            "RealAgnosticInteractionBlock"
        ],
        num_interactions=2,
        num_elements=len(zs),
        hidden_irreps=o3.Irreps(hidden_irreps),
        MLP_irreps=o3.Irreps("16x0e"),
        atomic_energies=np.array([1.0, 2.0, 3.0]),
        avg_num_neighbors=3.0,
        atomic_numbers=zs,
        correlation=3,
        gate=torch.nn.functional.silu,
        **options,
    ).eval()
    torch.save(model, tmp_path / "model")
    js = extract_symmetrix(tmp_path / "model", num_spline_points=256)
    # a random cluster with no pair closer than 0.9 A
    rng = np.random.default_rng(0)
    positions = np.zeros((0, 3))
    while len(positions) < 20:
        x = rng.uniform(0, 6.0, 3)
        if len(positions) == 0 or np.linalg.norm(positions - x, axis=1).min() > 0.9:
            positions = np.vstack([positions, x])
    types = rng.integers(len(zs), size=len(positions))
    total_charge = -1.0

    n = len(positions)
    send, recv = np.nonzero(~np.eye(n, dtype=bool))
    data = {
        "ptr": torch.tensor([0, n]),
        "batch": torch.zeros(n, dtype=torch.long),
        "node_attrs": torch.nn.functional.one_hot(
            torch.tensor(types), len(zs)
        ).double(),
        "head": torch.zeros(1, dtype=torch.int),
        "pbc": torch.zeros(3, dtype=torch.bool),
        "positions": torch.tensor(positions),
        "edge_index": torch.tensor(np.array([send, recv])),
        "shifts": torch.zeros(len(send), 3),
        "cell": torch.zeros(3, 3),
        "total_charge": torch.tensor([total_charge]),
    }
    raw = []
    hooks = [
        r.register_forward_hook(lambda m, i, o: raw.append(o)) for r in model.readouts
    ]
    ref = model(data, compute_force=False)
    for h in hooks:
        h.remove()
    raw = sum(raw).numpy(force=True)

    out, energies = evaluate(js, types, positions)
    assert out == pytest.approx(raw, rel=1e-6, abs=1e-6 * np.abs(raw).max())
    assert energies == pytest.approx(out[:, 0], rel=1e-9, abs=1e-9)
    res = outputs(js["emle"], out, types, total_charge)
    for key, value in res.items():
        expected = ref[key].numpy(force=True)
        assert value == pytest.approx(
            np.squeeze(expected), rel=1e-6, abs=1e-6 * np.abs(expected).max()
        ), key
    assert js["emle"]["a_Thole"] == model.a_Thole.item()
    assert js["emle"]["alpha_v_ratios"] == model.elements_alpha_v_ratios.tolist()

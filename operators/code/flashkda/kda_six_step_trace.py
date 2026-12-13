#!/usr/bin/env python3
"""Print the six chunk steps of the FlashKDA teaching trace.

The numbers match operators/code/flashkda/kda_scalar_trace.py:
K=V=1, two tokens, already-activated base-2 gates. This shape is for
hand calculation. The kernel itself uses CHUNK=16 and K=V=128.
"""
from math import exp
from typing import List, Sequence

Matrix = List[List[float]]


def transpose(a: Matrix) -> Matrix:
    return [list(row) for row in zip(*a)]


def matmul(a: Matrix, b: Matrix) -> Matrix:
    bt = transpose(b)
    return [[sum(x * y for x, y in zip(row, col)) for col in bt] for row in a]


def lower_triangle(a: Matrix, include_diagonal: bool) -> Matrix:
    return [
        [
            value if (j <= i if include_diagonal else j < i) else 0.0
            for j, value in enumerate(row)
        ]
        for i, row in enumerate(a)
    ]


def inverse_unit_lower_from_l(l: Matrix) -> Matrix:
    n = len(l)
    a = [[l[i][j] + float(i == j) for j in range(n)] for i in range(n)]
    inverse = [[0.0 for _ in range(n)] for _ in range(n)]
    for col in range(n):
        for row in range(n):
            rhs = float(row == col) - sum(
                a[row][k] * inverse[k][col] for k in range(row)
            )
            inverse[row][col] = rhs / a[row][row]
    return inverse


def scale_rows(a: Matrix, factors: Sequence[float]) -> Matrix:
    return [[value * factors[i] for value in row] for i, row in enumerate(a)]


def add(a: Matrix, b: Matrix) -> Matrix:
    return [[x + y for x, y in zip(ra, rb)] for ra, rb in zip(a, b)]


def sigmoid(x: float) -> float:
    return 1.0 / (1.0 + exp(-x))


def show(name: str, value: object) -> None:
    print(f"{name} = {value}")


def token_recurrence(
    q: Matrix,
    k: Matrix,
    v: Matrix,
    gates: Sequence[float],
    beta: Sequence[float],
    state: Matrix,
    scale: float,
) -> tuple[Matrix, Matrix]:
    """One token at a time, state layout [V, K]."""
    outputs: Matrix = []
    current = [row[:] for row in state]
    for t in range(len(gates)):
        decay = 2.0 ** gates[t]
        decayed = [[value * decay for value in row] for row in current]
        prediction = matmul(decayed, transpose([k[t]]))
        residual = [[v[t][i] - prediction[i][0]] for i in range(len(prediction))]
        update = [[beta[t] * residual[i][0]] for i in range(len(residual))]
        write = matmul(update, [k[t]])
        current = add(decayed, write)
        query = [[scale * q[t][0]]]
        outputs.append([row[0] for row in matmul(current, query)])
    return outputs, current


def main() -> None:
    q: Matrix = [[1.0], [1.0]]
    k: Matrix = [[1.0], [1.0]]
    v: Matrix = [[3.0], [4.0]]
    g_after_activation = [-1.0, -1.0]
    beta_logits = [0.0, 0.0]
    state: Matrix = [[2.0]]
    scale = 1.0

    beta = [sigmoid(x) for x in beta_logits]
    g_cumsum: List[float] = []
    running = 0.0
    for gate in g_after_activation:
        running += gate
        g_cumsum.append(running)
    g_total = g_cumsum[-1]

    print("step 1: prefix decay and four Q/K transforms")
    decay = [2.0 ** x for x in g_cumsum]
    inverse_decay = [2.0 ** (-x) for x in g_cumsum]
    k_decayed = scale_rows(k, decay)
    q_decayed = [[row[0] * factor * scale] for row, factor in zip(q, decay)]
    k_inv = scale_rows(k, inverse_decay)
    k_restored = scale_rows(k_inv, [2.0 ** g_total] * len(k_inv))
    show("beta", beta)
    show("g_cumsum", g_cumsum)
    show("g_total", g_total)
    show("K_decay", k_decayed)
    show("Q_decay", q_decayed)
    show("K_inv", k_inv)
    show("K_restored", k_restored)

    print("step 2: L and Mqk")
    raw_k_interaction = matmul(k_decayed, transpose(k_inv))
    l = scale_rows(lower_triangle(raw_k_interaction, include_diagonal=False), beta)
    mqk = lower_triangle(matmul(q_decayed, transpose(k_inv)), include_diagonal=True)
    show("K_decay @ K_inv.T", raw_k_interaction)
    show("L", l)
    show("Mqk", mqk)

    print("step 3: INV = (I + L)^-1")
    inv = inverse_unit_lower_from_l(l)
    show("INV", inv)

    print("step 4: residual and U")
    old_state_prediction = matmul(k_decayed, transpose(state))
    residual = [[x - y for x, y in zip(rv, pv)] for rv, pv in zip(v, old_state_prediction)]
    v_adjusted = scale_rows(residual, beta)
    u = matmul(inv, v_adjusted)
    show("K_decay @ S.T", old_state_prediction)
    show("residual", residual)
    show("V_tilde", v_adjusted)
    show("U", u)

    print("step 5: output")
    direct_output = matmul(q_decayed, transpose(state))
    correction = matmul(mqk, u)
    output = add(direct_output, correction)
    show("Q_decay @ S.T", direct_output)
    show("Mqk @ U", correction)
    show("O", output)

    print("step 6: next state")
    delta_state = transpose(matmul(transpose(k_restored), u))
    decayed_state = scale_rows(state, [2.0 ** g_total])
    next_state = add(decayed_state, delta_state)
    show("decayed state", decayed_state)
    show("delta_state", delta_state)
    show("S_new", next_state)

    token_output, token_state = token_recurrence(
        q, k, v, g_after_activation, beta, state, scale
    )
    print("token recurrence")
    show("token output", token_output)
    show("token state", token_state)

    assert output == [[2.0], [2.5]]
    assert next_state == [[2.5]]
    assert token_output == output
    assert token_state == next_state
    print("six-step check: PASS")


if __name__ == "__main__":
    main()

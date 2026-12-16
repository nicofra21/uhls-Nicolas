from collections import defaultdict

import highspy

h = highspy.Highs()


def ilp_optimize(design, exg_graph, area_by_unit):

    nodes = [node.id for node in design.regions[0].nodes]
    node_index = {node_id: i for i, node_id in enumerate(nodes)}
    n = len(nodes)

    units = list(exg_graph.functional_units)
    units.append("__VIRTUAL__")

    executable = defaultdict(list)

    for unit, opcode, ii, latency in exg_graph.edges:
        executable[opcode].append((unit, latency))

    M = {}
    D = {}

    virtual_unit = "__VIRTUAL__"

    for i, node in enumerate(design.regions[0].nodes):
        opcode = node.opcode

        is_virtual = opcode == "nop" or opcode == "ret"

        if is_virtual:
            M[i] = [virtual_unit]
            D[i] = {virtual_unit: 0}
        else:
            candidates = executable.get(opcode, [])

            if not candidates:
                raise ValueError(
                    f"No compatible unit for node {node.id}" f"(opcode={opcode})"
                )

                M[i] = [unit for unit, latency in candidates]
                D[i] = {unit: latency for unit, latency in candidates}

    area_by_unit.update({virtual_unit: 0.0})

    A = area_by_unit

    F = [
        node.id
        for node in design.regions[0].nodes
        if node.attributes.get("role") == "sink"
    ]

    if not F:
        outgoing = {node_id: 0 for node_id in nodes}

        for edge in design.regions[0].edges:
            if edge.kind == "data":
                outgoing[edge.source] += 1

        F = [node_id for node_id in nodes if outgoing[node_id] == 0]

    E = [[0] * n for _ in range(n)]

    for edge in design.regions[0].edges:
        if edge.kind == "data":
            i = node_index[edge.source]
            j = node_index[edge.target]
            E[i][j] = 1

    max_control_steps = sum(
        max(D[i][m] for m in M[i]) for i in range(n) if M[i] != [virtual_unit]
    )

    N = max(max_control_steps, n) + 1

    K = {m: sum(1 for i in range(n) if m in M[i] and m != virtual_unit) for m in units}

    y = {
        i: h.addVariable(lb=0, type=highspy.HighsVarType.kInteger, name=f"y_{i}")
        for i in range(0, len(nodes))
    }

    w = {
        (m, k): h.addVariable(
            lb=0, ub=1, type=highspy.HighsVarType.kInteger, name=f"w_{m}_{k}"
        )
        for m in units
        for k in range(K[m])
    }

    z = {
        (i, m, k): h.addVariable(
            lb=0, ub=1, type=highspy.HighsVarType.kInteger, name=f"z_{i}_{m}_{k}"
        )
        for i in range(n)
        for m in M[i]
        for k in range(K[m])
    }

    p = {
        (i, j, m, k): h.addVariable(
            lb=0,
            ub=1,
            type=highspy.HighsVarType.kInteger,
            name=f"p_{i}_{j}_{m}_{k}",
        )
        for m in units
        if m != virtual_unit
        for k in range(K[m])
        for i in range(n)
        for j in range(i + 1, n)
        if m in M[i] and m in M[j]
    }

    T = h.addVariable(lb=0, type=highspy.HighsVarType.kInteger, name="T")

    h.minimize(100 * T + h.qsum(w[m, k] * A[m] for m in units for k in range(K[m])))

    for i in range(n):
        h.addConstr(y[i] >= 0)

    for i in range(n):
        if M[i] == [virtual_unit]:
            continue

        h.addConstr(h.qsum(z[i, m, k] for m in M[i] for k in range(K[m])) == 1)

    for i in range(n):
        if M[i] == [virtual_unit]:
            continue
        for m in M[i]:
            for k in range(K[m]):
                h.addConstr(z[i, m, k] <= w[m, k])

    for m in units:
        for k in range(K[m] - 1):
            h.addConstr(w[m, k] >= w[m, k + 1])

    for f in F:
        i = nodes.index(f)
        h.addConstr(
            y[i] + h.qsum(z[i, m, k] * D[i][m] for m in M[i] for k in range(K[m])) <= T
        )

    for i in range(n):
        for j in range(n):
            if E[i][j] == 1:
                h.addConstr(
                    y[i]
                    + h.qsum(z[i, m, k] * D[i][m] for m in M[i] for k in range(K[m]))
                    <= y[j]
                )

    for m in units:
        if m == virtual_unit:
            continue

        for k in range(K[m]):
            for i in range(n):
                for j in range(i + 1, n):

                    if m not in M[i] or m not in M[j]:
                        continue

                    h.addConstr(
                        y[i] + D[i][m]
                        <= y[j]
                        + N * (1 - p[i, j, m, k])
                        + N * (2 - z[i, m, k] - z[j, m, k])
                    )

                    h.addConstr(
                        y[j] + D[j][m]
                        <= y[i] + N * p[i, j, m, k] + N * (2 - z[i, m, k] - z[j, m, k])
                    )

    h.run()

    status = h.getModelStatus()

    print("Status:", status)

    if status == highspy.HighsModelStatus.kOptimal:

        print("Objective:", h.getObjectiveValue())
        print("Makespan:", h.val(T))

        print("\nInstantiated hardware:")

        for m in units:
            for k in range(K[m]):
                if round(h.val(w[m, k])) == 1:
                    print(f"{m}, instance {k}")

        print("\nSchedule:")

        for i, node in enumerate(design.regions[0].nodes):

            start = round(h.val(y[i]))

            if not M[i]:
                print(node.id, node.opcode, "CTRL", start)
                continue

            for m in M[i]:
                for k in range(K[m]):

                    if round(h.val(z[i, m, k])) == 1:
                        delay = D[i][m]

                        print(
                            node.id,
                            node.opcode,
                            "Unit:",
                            m,
                            "Instance:",
                            k,
                            "Start:",
                            start,
                            "End:",
                            start + delay - 1,
                        )

"""Estimate B=1 MoE decode expert-weight bytes for one layer."""


def main() -> None:
    cold_mb = 2 * 336
    print(f"Mixtral cold experts: 2 * 336 MB = {cold_mb} MB")
    k = 8
    params_per_expert = 1_000_000
    bytes_per_param = 1
    active = k * params_per_expert * bytes_per_param
    print(
        "active expert bytes: "
        f"k={k}, params_per_expert={params_per_expert}, "
        f"bytes_per_param={bytes_per_param} -> {active}"
    )


if __name__ == "__main__":
    main()

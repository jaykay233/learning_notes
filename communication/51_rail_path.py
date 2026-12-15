"""Print rail paths for same-index and cross-index GPU messages."""


def rail_path(src_gpu: int, dst_gpu: int) -> str:
    if src_gpu == dst_gpu:
        return f"NIC{src_gpu} -> Leaf{src_gpu} -> NIC{dst_gpu}"
    return (
        f"NIC{src_gpu} -> Leaf{src_gpu} -> Spine -> "
        f"Leaf{dst_gpu} -> NIC{dst_gpu}"
    )


def main() -> None:
    examples = [(0, 0), (0, 3)]
    for src, dst in examples:
        print(
            f"A.GPU{src} -> B.GPU{dst}  rail {src} -> {dst}  "
            f"path: {rail_path(src, dst)}"
        )

    messages = [(i, i) for i in range(8)] + [(0, j) for j in range(8)]
    same = sum(1 for src, dst in messages if src == dst)
    cross = len(messages) - same
    print(f"same-rail messages: {same}")
    print(f"cross-rail messages: {cross}")


if __name__ == "__main__":
    main()

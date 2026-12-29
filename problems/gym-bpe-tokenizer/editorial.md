# Editorial: Deterministic Byte-Level BPE

Operating on raw UTF-8 bytes (`0..255`) guarantees zero `<unk>` tokens for any Unicode string. Notice that **tie-breaking** matters for deterministic training across platforms: selecting the pair maximizing `(count, -pair[0], -pair[1])` (or minimizing `(-count, pair)`) ensures reproducible merge tables.

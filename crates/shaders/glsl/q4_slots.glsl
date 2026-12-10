// Decode descriptors: input position pointer, recurrent offset, KV offset.
uint decode_slot(uint mask, uint row) {
    for (uint i = 0u; i < row; i++) mask &= mask - 1u;
    return uint(findLSB(mask));
}
